from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import torch

from CausalCZSL.splits.stratified import select_stratified_indices
from CausalCZSL.train.dataset import TrainingDataset
from CausalCZSL.train.train_czsl import resolve_config, load_config, train_baseline_czsl, BaselineTrainConfig

def is_debug_mode():
    return (
        sys.gettrace() is not None or
        'pydevd' in sys.modules or
        'VSCODE_PID' in os.environ
    )


def train(cfg_raw: Dict[str, Any], *, seed: Optional[int] = None, limit_stratified: Optional[int] = None) -> int:
    cfg = resolve_config(cfg_raw, seed_override=seed)
    if limit_stratified is not None:
        if int(limit_stratified) <= 0:
            raise SystemExit(f"[train] --limit-stratified must be positive, got {limit_stratified}")
        cfg = replace(cfg, limit_stratified=int(limit_stratified))

    if cfg.dataset != "mit_states":
        raise SystemExit(f"Unsupported dataset: {cfg.dataset}")

    index_csv = Path(cfg.index_csv)
    cache_dir = Path(cfg.cache_dir)
    split_file = Path(cfg.split_file)

    if not split_file.exists():
        raise SystemExit(
            f"[train] missing split CSV: {split_file}\n"
            f"Run: python -m scripts.splits --config configs/splits_csv_mit_states.yaml"
        )

    run_dir = Path(cfg.run_dir) / f"{cfg.dataset}_seed{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg_src = cfg_raw if isinstance(cfg_raw, dict) else {"config": cfg_raw}
    (run_dir / "config_resolved.json").write_text(
        json.dumps({**cfg_src, "_resolved": cfg.__dict__}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    env_csv_path = None
    if BaselineTrainConfig.needs_env_ids(cfg):
        env_csv_path = Path(cfg.env_csv) if cfg.env_csv is not None else None

    ds = TrainingDataset(
        index_csv=index_csv,
        cache_dir=cache_dir,
        split_file=split_file,
        env_csv=env_csv_path,
        normalize_image_embeddings=bool(cfg.normalize_image_embeddings),
    )
    if cfg.limit_stratified is not None:
        sel = select_stratified_indices(
            pair_ids_full=ds.pair_ids.detach().cpu().numpy().astype(np.int64, copy=False),
            splits_full=np.asarray(ds.split.labels, dtype=object),
            limit=int(cfg.limit_stratified),
            seed=int(cfg.seed),
        )
        ds = ds.take(sel)

    cache_meta = dict(ds.meta.get("cache", {}))
    split_meta = dict(ds.meta.get("split", {}))
    metrics = train_baseline_czsl(dataset=ds, config=cfg, run_dir=run_dir)

    report = {
        "config": cfg.__dict__, 
        "cache_metadata": cache_meta, 
        "split_metadata": split_meta, 
        "metrics": metrics
    }
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[train] wrote run dir: {run_dir}")
    print(
        f"[train] best_val_epoch: {metrics.get('best_val_epoch')} "
        f"best_test_epoch: {metrics.get('best_test_epoch')}"
        f"best_val_top1: {metrics.get('best_val_top1'):<.4f} "
        f"best_test_top1: {metrics.get('best_test_top1'):<.4f} "
        f"best_val_loss: {metrics.get('best_val_loss'):<.4f} "
    )
    return 0


def train_wrapper(kwargs: Dict[str, Any]) -> int:
    """Wrapper function for parallel execution of train().
    
    Args:
        kwargs: Dictionary containing cfg_raw, seed, and limit_stratified
        
    Returns:
        Exit code (0 for success)
    """
    try:
        cfg_raw = kwargs["cfg_raw"]
        seed = kwargs.get("seed")
        limit_stratified = kwargs.get("limit_stratified")
        return train(cfg_raw, seed=seed, limit_stratified=limit_stratified)
    except Exception as e:
        print(f"[train_wrapper] ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


def execute_parallel(
    task_list: list[Tuple[str, Dict[str, Any], int, Optional[int]]],
    max_workers: int,
) -> None:
    """Execute training tasks in parallel.
    
    Args:
        task_list: List of (name, cfg_merged, seed, limit) tuples
        max_workers: Maximum number of parallel processes
    """
    if max_workers <= 1:
        for name, cfg_merged, seed, limit in task_list:
            msg = f"[parallel] exp={name} seed={seed} limit={limit}"
            print(msg)
            train(cfg_merged, seed=seed, limit_stratified=limit)
        return
    
    tasks = [
        {
            "name": name,
            "cfg_raw": cfg_merged,
            "seed": seed,
            "limit_stratified": limit
        }
        for name, cfg_merged, seed, limit in task_list
    ]
    
    print(f"[parallel] Starting {len(tasks)} tasks with {max_workers} workers")
    
    with cf.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(train_wrapper, task): task["name"]
            for task in tasks
        }
        
        for future in cf.as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
                print(f"[parallel] Completed {name} (exit_code={result})")
            except Exception as e:
                print(f"[parallel] FAILED {name}: {e}")


def _parse_seeds(raw: str) -> list[int]:
    seeds: list[int] = []
    for part in (raw or "").split(","):
        s = part.strip()
        if not s:
            continue
        seeds.append(int(s))
    if not seeds:
        raise SystemExit("[train] --seeds must contain at least one integer seed (e.g. 0 or 0,1,2)")
    return seeds


def _with_overrides(cfg_raw: Dict[str, Any], **updates: Any) -> Dict[str, Any]:
    out = dict(cfg_raw or {})
    out.update({k: v for k, v in updates.items() if v is not None})
    return out


def run_test_flow(cfg_raw: Dict[str, Any], *, config_path: Path, out_root: Path, seeds: Iterable[int], skip_full: bool) -> int:
    out_root = Path(out_root)
    seeds = list(seeds)
    primary_seed = int(seeds[0])

    def run_step(name: str, *, seed: int, limit: Optional[int], overrides: Dict[str, Any]) -> None:
        step_dir = out_root / name
        merged = _with_overrides(cfg_raw, run_dir=str(step_dir), **overrides)
        print(f"[flow] step={name} seed={seed} limit={limit} run_dir={step_dir}")
        train(merged, seed=seed, limit_stratified=limit)

    # 1) Quick sanity (very small cap)
    run_step("01_sanity_limit2000", seed=primary_seed, limit=2000, overrides={})

    # 2) Dev-sized run to validate trends
    run_step("02_dev_limit10000", seed=primary_seed, limit=10000, overrides={})

    # 3) Full run (optional)
    if not skip_full:
        run_step("03_full", seed=primary_seed, limit=None, overrides={})

    print(f"[flow] done. outputs in: {out_root}")
    print(f"[flow] config source: {config_path}")
    return 0


def run_baseline_param_sweep(
    cfg_raw: Dict[str, Any],
    *,
    config_path: Path = Path("configs/baseline_mit_states.yaml"),
    out_root: Path = Path("artifacts/runs/sweep_baseline"),
    seeds: Iterable[int] = (0,),
    limit_stratified: int = 0,
    dry_run: bool = False,
    max_workers: int = 1,
) -> int:
    out_root = Path(out_root)
    seeds = list(seeds)

    limit: Optional[int] = None
    if int(limit_stratified) > 0:
        limit = int(limit_stratified)

    def neg255(*, same_attr: int, same_obj: int) -> Dict[str, Any]:
        # Must satisfy: n_negatives == n_neg_same_attr + n_neg_same_obj + n_neg_random
        same_attr = int(same_attr)
        same_obj = int(same_obj)
        n_negatives = 255
        n_neg_random = int(n_negatives - same_attr - same_obj)
        if n_neg_random < 0:
            raise ValueError("Invalid negatives: same_attr + same_obj exceeds n_negatives=255")
        return {
            "n_negatives": n_negatives,
            "n_neg_same_attr": same_attr,
            "n_neg_same_obj": same_obj,
            "n_neg_random": n_neg_random,
        }

    sweep: list[tuple[str, Dict[str, Any]]] = [
        # Temperature sweep 
        ("softmax_add_t003", {"loss": "softmax", "composition": "add", "temperature": 0.03}),
        ("softmax_add_t005", {"loss": "softmax", "composition": "add", "temperature": 0.05}),
        ("softmax_add_t007", {"loss": "softmax", "composition": "add", "temperature": 0.07}),
        ("softmax_add_t010", {"loss": "softmax", "composition": "add", "temperature": 0.10}),

        ("softmax_gated_t003", {"loss": "softmax", "composition": "gated_interaction", "temperature": 0.03}),
        ("softmax_gated_t005", {"loss": "softmax", "composition": "gated_interaction", "temperature": 0.05}),
        ("softmax_gated_t007", {"loss": "softmax", "composition": "gated_interaction", "temperature": 0.07}),
        ("softmax_gated_t010", {"loss": "softmax", "composition": "gated_interaction", "temperature": 0.10}),

        # Optimizer ablation 
        ("adamw_add_lr3e4", {"optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2, "composition":"add"}),
        ("adamw_add_lr1e4", {"optimizer": "adamw", "lr": 1e-4, "weight_decay": 1e-2, "composition":"add"}),
        ("adamw_add_lr5e5", {"optimizer": "adamw", "lr": 5e-5, "weight_decay": 1e-2, "composition":"add"}),

        ("adamw_gated_lr3e4", {"optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2, "composition":"gated_interaction"}),
        ("adamw_gated_lr1e4", {"optimizer": "adamw", "lr": 1e-4, "weight_decay": 1e-2, "composition":"gated_interaction"}),
        ("adamw_gated_lr5e5", {"optimizer": "adamw", "lr": 5e-5, "weight_decay": 1e-2, "composition":"gated_interaction"}),

        # decouple_lambda
        ("decouple_0_add", {"decouple_lambda": 0.0, "composition": "add"}),
        ("decouple_1_add", {"decouple_lambda": 1.0, "composition": "add"}),
        ("decouple_10_add", {"decouple_lambda": 10.0, "composition": "add"}),
        ("decouple_50_add", {"decouple_lambda": 50.0, "composition": "add"}),
        ("decouple_100_add", {"decouple_lambda": 100.0, "composition": "add"}),

        ("decouple_0_gated", {"decouple_lambda": 0.0, "composition": "gated_interaction"}),
        ("decouple_1_gated", {"decouple_lambda": 1.0, "composition": "gated_interaction"}),
        ("decouple_10_gated", {"decouple_lambda": 10.0, "composition": "gated_interaction"}),
        ("decouple_50_gated", {"decouple_lambda": 50.0, "composition": "gated_interaction"}),
        ("decouple_100_gated", {"decouple_lambda": 100.0, "composition": "gated_interaction"}),


        # Sampled NCE
        # ("nce_base", {"loss": "sampled_nce"}),
        # ("nce_lr3e4_t007_neg255", {"loss": "sampled_nce", "lr": 3e-4, "temperature": 0.07}),
        # ("nce_lr1e4_t007_neg255", {"loss": "sampled_nce", "lr": 1e-4, "temperature": 0.07}),
        # ("nce_lr5e5_t007_neg255", {"loss": "sampled_nce", "lr": 5e-5, "temperature": 0.07}),
        # ("nce_lr3e4_t010_neg255", {"loss": "sampled_nce", "lr": 3e-4, "temperature": 0.10}),
        # ("nce_lr1e4_t010_neg255", {"loss": "sampled_nce", "lr": 1e-4, "temperature": 0.10}),
        # ("nce_lr5e5_t010_neg255", {"loss": "sampled_nce", "lr": 5e-5, "temperature": 0.10}),
        # ("nce_lr3e4_t007_hard", {"loss": "sampled_nce", "lr": 3e-4, "temperature": 0.07, **neg255(same_attr=96, same_obj=96)}),
        # ("nce_lr1e4_t007_hard", {"loss": "sampled_nce", "lr": 1e-4, "temperature": 0.07, **neg255(same_attr=96, same_obj=96)}),
        # ("nce_lr5e5_t007_hard", {"loss": "sampled_nce", "lr": 5e-5, "temperature": 0.07, **neg255(same_attr=96, same_obj=96)}),
    ]

    tasks = []
    for name, overrides in sweep:
        step_dir = out_root / name
        merged = _with_overrides(cfg_raw, run_dir=str(step_dir), **overrides)
        for seed in seeds:
            msg = f"[baseline_sweep] exp={name} seed={int(seed)} limit={limit} run_dir={step_dir}"
            print(msg)
            if dry_run:
                continue
            tasks.append((name, merged, int(seed), limit))
    
    if tasks and not dry_run:
        execute_parallel(tasks, max_workers=max_workers)

    print(f"[baseline_sweep] done. outputs in: {out_root}")
    print(f"[baseline_sweep] config source: {config_path}")
    return 0

def run_causal_full_sweep(
    cfg_raw: Dict[str, Any],
    *,
    config_path: Path = Path("configs/causal_full.yaml"),
    out_root: Path = Path("artifacts/runs/sweep_causal"),
    seeds: Iterable[int] = (0,),
    limit_stratified: int = 0,
    dry_run: bool = False,
    max_workers: int = 1,
) -> int:
    out_root = Path(out_root)
    seeds = list(seeds)

    limit: Optional[int] = None
    if int(limit_stratified) > 0:
        limit = int(limit_stratified)

    # Keep this sweep structured (not a full factorial grid) to avoid a combinatorial explosion.
    # The intent is to (1) do component ablations, then (2) separately tune each causal knob.
    sweep: list[tuple[str, Dict[str, Any]]] = [
        # ("full", {}),
        # Component ablations (match causal_full defaults unless overridden).
        # ("ablate_no_decouple", {"decouple_lambda": 0.0}),
        # ("ablate_no_inv", {"lambda_inv": 0.0}),
        # ("ablate_no_adv", {"gamma_adv_max": 0.0, "enable_env_probe": False}),

        # Invariance strength (keep adv enabled as in config).
        # ("inv_var_0.1", {"lambda_inv": 0.1, "inv_method": "group_var"}),
        # ("inv_var_0.5", {"lambda_inv": 0.5, "inv_method": "group_var"}),
        # ("inv_var_1.5", {"lambda_inv": 1.5, "inv_method": "group_var"}),
        # ("inv_var_2.0", {"lambda_inv": 2.0, "inv_method": "group_var"}),
        # ("inv_var_2.5", {"lambda_inv": 2.5, "inv_method": "group_var"}),
        # ("inv_var_3.0", {"lambda_inv": 3.0, "inv_method": "group_var"}),
        # ("inv_var_4.0", {"lambda_inv": 4.0, "inv_method": "group_var"}),

        # ("inv_dro_0.1", {"lambda_inv": 0.1, "inv_method": "group_dro"}),
        # ("inv_dro_0.5", {"lambda_inv": 0.5, "inv_method": "group_dro"}),
        # ("inv_dro_1.5", {"lambda_inv": 1.5, "inv_method": "group_dro"}),
        # ("inv_dro_2.0", {"lambda_inv": 2.0, "inv_method": "group_dro"}),
        # ("inv_dro_2.5", {"lambda_inv": 2.5, "inv_method": "group_dro"}),
        # ("inv_dro_3.0", {"lambda_inv": 3.0, "inv_method": "group_dro"}),
        # ("inv_dro_4.0", {"lambda_inv": 4.0, "inv_method": "group_dro"}),

        # Adversary dimension
        # ("adv_dim_0vs512", {"env_probe_hidden_dim": 0, "image_adapter_hidden_dim": 512, "lambda_inv": 0.0}),
        # ("adv_dim_128vs512", {"env_probe_hidden_dim": 128, "image_adapter_hidden_dim": 512, "lambda_inv": 0.0}),
        # ("adv_dim_256vs512", {"env_probe_hidden_dim": 256, "image_adapter_hidden_dim": 512, "lambda_inv": 0.0}),

        # ("adv_dim_128vs1024", {"env_probe_hidden_dim": 128, "image_adapter_hidden_dim": 1024, "lambda_inv": 0.0}),
        # ("adv_dim_256vs1024", {"env_probe_hidden_dim": 256, "image_adapter_hidden_dim": 1024, "lambda_inv": 0.0}),
        # ("adv_dim_512vs1024", {"env_probe_hidden_dim": 512, "image_adapter_hidden_dim": 1024, "lambda_inv": 0.0}),

        # Adversary strength
        ("adv_gamma_max_0.00", {"gamma_adv_max": 0.00, "lambda_inv": 0.0}),
        # ("adv_gamma_max_0.25", {"gamma_adv_max": 0.25, "lambda_inv": 0.0}),
        # ("adv_gamma_max_0.50", {"gamma_adv_max": 0.50, "lambda_inv": 0.0}),
        ("adv_gamma_max_1.00", {"gamma_adv_max": 1.00, "lambda_inv": 0.0}),
        ("adv_gamma_max_2.00", {"gamma_adv_max": 2.00, "lambda_inv": 0.0}),

        # Decouple strength (keep inv+adv enabled as in config).
        # ("decouple_1", {"decouple_lambda": 1.0}),
        # ("decouple_10", {"decouple_lambda": 10.0}),
        # ("decouple_50", {"decouple_lambda": 50.0}),
        # ("decouple_100", {"decouple_lambda": 100.0}),
    ]

    tasks = []
    for name, overrides in sweep:
        step_dir = out_root / name
        merged = _with_overrides(cfg_raw, run_dir=str(step_dir), **overrides)
        for seed in seeds:
            msg = f"[causal_full_sweep] exp={name} seed={int(seed)} limit={limit} run_dir={step_dir}"
            print(msg)
            if dry_run:
                continue
            tasks.append((name, merged, int(seed), limit))
    
    if tasks and not dry_run:
        execute_parallel(tasks, max_workers=max_workers)

    print(f"[causal_full_sweep] done. outputs in: {out_root}")
    print(f"[causal_full_sweep] config source: {config_path}")
    return 0


def run_train(cfg_raw, config_path, seeds, mode, dry_run, out_root, limit_stratified=0, max_workers=1) -> int:
    if mode == "train":
        limit: Optional[int] = int(limit_stratified) if int(limit_stratified) > 0 else None
        for seed in seeds:
            print(f"[train] seed={seed} limit={limit}")
            train(cfg_raw, seed=seed, limit_stratified=limit)
        return 0

    if mode == "test_flow":
        out_root = out_root or Path("artifacts/runs/test_flow")
        return run_test_flow(cfg_raw, config_path=config_path, out_root=out_root, seeds=seeds, skip_full=False)
    
    if mode == "sweep_baseline":
        out_root = out_root or Path("artifacts/runs/sweep_baseline")
        return run_baseline_param_sweep(
            cfg_raw,
            config_path=config_path,
            out_root=out_root,
            seeds=seeds,
            dry_run=dry_run,
            max_workers=max_workers,
        )

    if mode == "sweep_causal":
        out_root = out_root or Path("artifacts/runs/sweep_causal")
        return run_causal_full_sweep(
            cfg_raw,
            config_path=config_path,
            out_root=out_root,
            seeds=seeds,
            dry_run=dry_run,
            max_workers=max_workers,
        )

    raise SystemExit(f"Unsupported --mode: {mode!r}")

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a baseline CZSL head on cached embeddings.")
    p.add_argument("--config", type=Path, default=Path("configs/baseline_mit_states.yaml"), help="Path to JSON/YAML config.")
    p.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "test_flow", "sweep_baseline", "sweep_causal"],
        help="Which routine to run.",
    )
    p.add_argument(
        "--seeds",
        type=str,
        default="0",
        help="Comma-separated list of seeds to run (e.g. 0 or 0,1,2).",
    )
    p.add_argument("--out-root", type=Path, default=None, help="Optional override for run_dir/out_root (depends on mode).")
    p.add_argument("--limit-stratified", type=int, default=0, help="Optional stratified cap (0 disables).")
    p.add_argument("--dry-run", action="store_true", help="Print planned runs but do not train.")
    p.add_argument("--max-workers", type=int, default=1, help="Max parallel workers for sweep modes (default: 1 = sequential).")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    seeds = _parse_seeds(args.seeds)
    cfg_raw = load_config(args.config)

    if is_debug_mode():
        print("[train] DEBUG MODE ACTIVE")

        seeds = [
            42, 
            193,
            14,
            ]

        args.config = Path("configs/causal_full.yaml")
        args.mode = "sweep_causal"
        # args.mode = "train"
        # args.mode = "sweep_baseline"
        args.dry_run = False
        args.limit_stratified = 0
        args.max_workers = 4
        args.out_root = Path("artifacts/runs/debug_causal_full_sweep")

        cfg_raw = load_config(args.config)
        # cfg_raw["loss"] = "sampled_nce"
        # cfg_raw["run_dir"] = "artifacts/runs/causal_full_sampled_nce"

    raise SystemExit(run_train(
        cfg_raw=cfg_raw,
        config_path=args.config,
        out_root=args.out_root,
        seeds=seeds,
        mode=args.mode,
        dry_run=args.dry_run,
        limit_stratified=args.limit_stratified,
        max_workers=args.max_workers,
    ))
