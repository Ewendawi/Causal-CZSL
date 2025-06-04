from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from CausalCZSL.eval.eval_czsl import evaluate_model
from CausalCZSL.models.czsl_baseline import CZSLBaseline
from CausalCZSL.splits.stratified import select_stratified_indices
from CausalCZSL.train.dataset import TrainingDataset
from CausalCZSL.train.train_czsl import BaselineTrainConfig
from CausalCZSL.train.train_czsl import resolve_config, resolve_device
from CausalCZSL.train.train_czsl import load_config 
from CausalCZSL.train.train_utils import load_image_adapter


@dataclass(frozen=True)
class EvalConfig:
    run_dir: str
    index_csv: str
    cache_dir: str
    split_file: str
    out: Optional[str] = None

    batch_size: Optional[int] = None
    probes: bool = False
    probe_seed: int = 0


def _resolve_eval_config(cfg_raw: Optional[Dict[str, Any]], *, overrides: Dict[str, Any]) -> EvalConfig:
    merged: Dict[str, Any] = dict(cfg_raw or {})
    merged.update({k: v for k, v in (overrides or {}).items() if v is not None})

    def req_str(key: str) -> str:
        v = merged.get(key)
        if v is None:
            raise SystemExit(f"[eval_ds] missing required eval config key: {key}")
        s = str(v).strip()
        if not s:
            raise SystemExit(f"[eval_ds] eval config key '{key}' cannot be empty")
        return s

    def opt_str(key: str) -> Optional[str]:
        v = merged.get(key)
        if v is None:
            return None
        s = str(v).strip()
        return s or None

    def opt_int(key: str) -> Optional[int]:
        v = merged.get(key)
        if v is None:
            return None
        try:
            return int(v)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[eval_ds] eval config key '{key}' must be int, got: {v!r}") from e

    probes_raw = merged.get("probes")
    probes_val = bool(probes_raw) if probes_raw is not None else False

    probe_seed_raw = merged.get("probe_seed")
    try:
        probe_seed_val = int(probe_seed_raw) if probe_seed_raw is not None else 0
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"[eval_ds] eval config key 'probe_seed' must be int, got: {probe_seed_raw!r}") from e

    return EvalConfig(
        run_dir=req_str("run_dir"),
        index_csv=req_str("index_csv"),
        cache_dir=req_str("cache_dir"),
        split_file=req_str("split_file"),
        out=opt_str("out"),
        batch_size=opt_int("batch_size"),
        probes=probes_val,
        probe_seed=probe_seed_val,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained CZSL (dataloader/TrainingDataset) run directory and write a report.")
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/eval_config.yaml"),
        help="JSON/YAML eval config containing all eval arguments.",
    )
    return p.parse_args()


def _read_resolved_config(run_dir: Path) -> Dict[str, Any]:
    cfg_path = Path(run_dir) / "config_resolved.json"
    if not cfg_path.exists():
        raise SystemExit(f"[eval_ds] missing config_resolved.json in run_dir: {run_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    resolved = raw.get("_resolved")
    if not isinstance(resolved, dict):
        raise SystemExit(f"[eval_ds] invalid config_resolved.json (missing _resolved dict): {cfg_path}")
    return resolved


def _write_csv_summary(path: Path, report: Dict[str, Any]) -> None:
    rows: list[Dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        m = ((report.get("metrics") or {}).get(split_name) or {})
        gzsl = (m.get("gzsl_top1") or {}) if isinstance(m, dict) else {}
        bias_val = (
            (((report.get("metrics") or {}).get("gzsl") or {}).get(split_name) or {}) if split_name in ("val", "test") else {}
        )
        rows.append(
            {
                "run_dir": str(report.get("run_dir", "")),
                "split": split_name,
                "top1": m.get("top1"),
                "loss": m.get("loss"),
                "gzsl_seen_acc": gzsl.get("seen_acc"),
                "gzsl_unseen_acc": gzsl.get("unseen_acc"),
                "gzsl_hm": gzsl.get("harmonic_mean"),
                "bias_auc_su": bias_val.get("auc_su"),
                "bias_best_hm": (bias_val.get("best") or {}).get("harmonic_mean"),
                "bias_best_bias": (bias_val.get("best") or {}).get("bias"),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def evaluate_run_dir(
    run_dir: Path,
    *,
    index_csv: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    split_file: Optional[Path] = None,
    batch_size_override: Optional[int] = None,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    cfg_resolved = _read_resolved_config(run_dir)
    cfg = resolve_config(cfg_resolved, seed_override=None)
    if cfg.dataset != "mit_states":
        raise SystemExit(f"[eval_ds] unsupported dataset: {cfg.dataset}")

    ckpt_path = run_dir / "model_best.npz"
    if not ckpt_path.exists():
        raise SystemExit(f"[eval_ds] missing checkpoint: {ckpt_path}")

    index_csv = Path(index_csv) if index_csv is not None else Path(cfg.index_csv)
    cache_dir = Path(cache_dir) if cache_dir is not None else Path(cfg.cache_dir)
    split_file = Path(split_file) if split_file is not None else Path(cfg.split_file)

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

    bs = int(batch_size_override) if batch_size_override is not None else max(256, int(cfg.batch_size))
    eval_bias_min = float(getattr(cfg, "eval_bias_min", -5.0))
    eval_bias_max = float(getattr(cfg, "eval_bias_max", 5.0))
    eval_bias_steps = int(getattr(cfg, "eval_bias_steps", 81))

    model = CZSLBaseline.load_npz(str(ckpt_path))
    device = resolve_device(cfg.device, fallback=torch.device("cpu"))
    model.to(device)
    model.eval()
    image_adapter = load_image_adapter(
        run_dir=run_dir,
        image_adapter=str(cfg.image_adapter),
        embedding_dim=int(ds.dim),
        device=torch.device("cpu"),
        hidden_dim=int(getattr(cfg, "image_adapter_hidden_dim", 0)),
        dropout=float(getattr(cfg, "image_adapter_dropout", 0.0)),
        strict=False,
        warn=True,
    )

    report: Dict[str, Any] = {
        "run_dir": str(run_dir) if run_dir is not None else "",
        "checkpoint": {"path": str(ckpt_path)} if ckpt_path is not None else {},
        "config": dict(cfg.__dict__ or {}),
        "data": {"index_csv": str(ds.index_csv), "cache_dir": str(ds.cache_dir), "split_file": str(ds.split_file)},
        "cache_metadata": dict(ds.meta.get("cache", {})),
        "split_metadata": dict(ds.meta.get("split", {})),
        "eval_settings": {
            "batch_size": int(bs),
            "eval_bias_min": float(eval_bias_min),
            "eval_bias_max": float(eval_bias_max),
            "eval_bias_steps": int(eval_bias_steps),
        },
    }

    eval_out = evaluate_model(
        dataset=ds,
        model=model,
        image_adapter=image_adapter,
        batch_size=int(bs),
        seed=int(cfg.seed),
        eval_bias_min=float(eval_bias_min),
        eval_bias_max=float(eval_bias_max),
        eval_bias_steps=int(eval_bias_steps),
        eval_gzsl=True,
    )

    report["eval_out"] = eval_out

    return report


def main() -> int:
    args = _parse_args()

    cfg_raw = load_config(Path(args.config))
    eval_cfg = _resolve_eval_config(cfg_raw, overrides={})

    report = evaluate_run_dir(
        Path(eval_cfg.run_dir),
        index_csv=Path(eval_cfg.index_csv),
        cache_dir=Path(eval_cfg.cache_dir),
        split_file=Path(eval_cfg.split_file),
        batch_size_override=eval_cfg.batch_size,
    )
    report["eval_config"] = asdict(eval_cfg)

    if eval_cfg.out is None:
        out_eval_dir = Path(eval_cfg.run_dir) / "eval_report.json"
        print(f"[eval_ds] warning: --out not specified, writing to: {out_eval_dir}")
        out = out_eval_dir
    else:
        out = Path(eval_cfg.out)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[eval_ds] wrote: {out}")

    out_csv = out.with_suffix(".csv")
    _write_csv_summary(out_csv, report)
    print(f"[eval_ds] wrote: {out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
