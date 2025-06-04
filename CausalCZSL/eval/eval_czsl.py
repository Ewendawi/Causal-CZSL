from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from CausalCZSL.metrics.czsl import evaluate_czsl_classification
from CausalCZSL.metrics.czsl import evaluate_gzsl_bias_sweep as metrics_evaluate_gzsl_bias_sweep
from CausalCZSL.models.czsl_baseline import CZSLBaseline
from CausalCZSL.models.env_probe import EnvProbe, EnvProbeConfig, ConditionalEnvProbe, ConditionalEnvProbeConfig
from CausalCZSL.train.dataloader import build_dataloader
from CausalCZSL.train.dataset import TrainingDataset


def evaluate_model(
    *,
    dataset: TrainingDataset,
    model: CZSLBaseline,
    image_adapter: torch.nn.Module | None = None,
    batch_size: int,
    seed: int,
    eval_bias_min: float,
    eval_bias_max: float,
    eval_bias_steps: int,
    eval_gzsl: bool = False,
) -> Dict[str, Any]:
    
    report: Dict[str, Any] = {}

    model.eval()
    device = model.device
    x_all = dataset.embeddings
    image_adapter_cpu: torch.nn.Module | None = None
    if image_adapter is not None:
        image_adapter_cpu = image_adapter.to(device="cpu")
        with torch.inference_mode():
            x_all = image_adapter_cpu(x_all.to(device="cpu", dtype=torch.float32)).to(dtype=torch.float32)

    bs = int(batch_size)
    pair_is_seen = torch.zeros((int(dataset.n_pairs),), dtype=torch.bool, device=device)

    counts = dataset.split.counts()
    report["split_counts"] = counts
    report["split"] = dict(dataset.meta.get("split", {}))

    for split_name, split_counts in counts.items():
        split_loader = build_dataloader(ds=dataset, split=split_name, batch_size=int(bs), shuffle=False, seed=int(seed))
        split_ds: TrainingDataset = split_loader.dataset  # type: ignore[assignment]

        if split_name == "train":
            pair_is_seen[torch.unique(split_ds.pair_ids.to(device=device, dtype=torch.long))] = True
        
        if split_name == "dropped":
            continue  # skip evaluation on dropped split

        split_x = split_ds.embeddings
        if image_adapter_cpu is not None:
            with torch.inference_mode():
                split_x = image_adapter_cpu(split_x.to(device="cpu", dtype=torch.float32)).to(dtype=torch.float32)  
        split_metrics = evaluate_czsl_classification(
            model=model,
            image_embeddings=split_x,
            pair_ids_true=split_ds.pair_ids,
            pair_attr_ids=split_ds.pair_attr_ids,
            pair_obj_ids=split_ds.pair_obj_ids,
            batch_size=int(bs),
            desc=f"Evaluating ({split_name})",
        )
        report[split_name] = split_metrics

    if eval_gzsl:
        bias_grid = torch.linspace(float(eval_bias_min), float(eval_bias_max), int(eval_bias_steps), device=device, dtype=torch.float32)
        gzsl_all = metrics_evaluate_gzsl_bias_sweep(
            model,
            x_all,
            dataset.pair_ids,
            dataset.pair_attr_ids,
            dataset.pair_obj_ids,
            pair_is_seen=pair_is_seen,
            bias_grid=bias_grid,
            batch_size=int(bs),
        )
        gzsl_all["definition"] = "pair_id appears in train split"
        report["gzsl"] = gzsl_all

    return report

def posthoc_env_probe_eval(
    *,
    dataset: TrainingDataset,
    adapter: nn.Module | None,
    seed: int,
    env_probe_hidden_dim: int,
    condition: str = "none",  # {"none","pair","obj"}
    condition_dim: int = 64,
    lr: float = 5e-3,
    epochs: int = 3,
    batch_size_train: int = 256,
    batch_size_eval: int = 512,
) -> Dict[str, Any] | None:
    """Train/eval a fresh env probe on frozen xb = adapter(x).

    This helps disambiguate whether low/high env accuracy is due to representation content
    vs. probe capacity/training dynamics during adversarial training.
    """

    if epochs <= 0:
        return None

    if dataset.env_ids is None:
        return None

    env_ids_all = dataset.env_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
    unique_env = torch.unique(env_ids_all, sorted=True)
    if int(unique_env.numel()) <= 1:
        return None

    n_envs = int(unique_env.numel())
    d = int(dataset.dim)

    cond = str(condition).strip().lower()
    if cond not in {"none", "pair", "obj"}:
        raise ValueError(f"Invalid condition: {condition} (expected none|pair|obj)")
    cond_dim_eff = int(condition_dim) if int(condition_dim) > 0 else 64

    seen_pair_mask: torch.Tensor | None = None
    if cond == "pair":
        try:
            train_idx = dataset.split_indices("train").detach().to(device="cpu", dtype=torch.long)
            train_pairs = dataset.pair_ids.index_select(0, train_idx).detach().to(device="cpu", dtype=torch.long)
            seen_pairs = torch.unique(train_pairs, sorted=False)
            seen_pair_mask = torch.zeros((int(dataset.n_pairs),), dtype=torch.bool, device="cpu")
            if int(seen_pairs.numel()) > 0:
                seen_pair_mask[seen_pairs] = True
        except Exception:
            seen_pair_mask = None

    # Freeze a CPU copy of the adapter to avoid mutating/moving the training-time module.
    adapter_cpu: nn.Module | None = None
    if adapter is not None:
        adapter_cpu = copy.deepcopy(adapter).to(device="cpu")
        adapter_cpu.eval()

    def env_y(env_raw: torch.Tensor) -> torch.Tensor:
        env_raw = env_raw.to(device="cpu", dtype=torch.long).reshape(-1)
        # unique_env is sorted and contains all values by construction.
        return torch.searchsorted(unique_env, env_raw)

    probe: nn.Module
    if cond == "none":
        probe = EnvProbe(
            EnvProbeConfig(
                input_dim=int(d),
                n_envs=int(n_envs),
                hidden_dim=int(env_probe_hidden_dim),
            )
        )
    else:
        n_conditions = int(dataset.n_pairs) if cond == "pair" else int(dataset.n_objects)
        probe = ConditionalEnvProbe(
            ConditionalEnvProbeConfig(
                base_input_dim=int(d),
                n_envs=int(n_envs),
                n_conditions=int(n_conditions),
                condition_dim=int(cond_dim_eff),
                hidden_dim=int(env_probe_hidden_dim),
            )
        )

    probe = probe.to(device="cpu", dtype=torch.float32)
    opt = torch.optim.AdamW(probe.parameters(), lr=float(lr), weight_decay=0.0)

    train_loader = build_dataloader(
        ds=dataset,
        split="train",
        batch_size=int(batch_size_train),
        shuffle=True,
        seed=int(seed),
    )

    # Keep it intentionally small/fast by default.
    for _ in range(int(epochs)):
        probe.train()
        for batch in train_loader:
            if batch.env_id is None:
                continue
            x = batch.x.to(device="cpu", dtype=torch.float32)
            with torch.no_grad():
                xb = adapter_cpu(x) if adapter_cpu is not None else x
            y = env_y(batch.env_id)
            if cond == "pair":
                cond_id = batch.pair_id.to(device="cpu", dtype=torch.long)
            elif cond == "obj":
                cond_id = batch.obj_id.to(device="cpu", dtype=torch.long)
            else:
                cond_id = None
            opt.zero_grad(set_to_none=True)
            logits = probe(xb, cond_id) if cond_id is not None else probe(xb)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

    def eval_split(split: str) -> Dict[str, float] | None:
        try:
            loader = build_dataloader(
                ds=dataset,
                split=str(split),
                batch_size=int(batch_size_eval),
                shuffle=False,
                seed=int(seed),
            )
        except Exception:
            return None

        probe.eval()
        total = 0
        correct = 0
        loss_sum = 0.0

        total_seen = 0
        correct_seen = 0
        loss_sum_seen = 0.0

        total_unseen = 0
        correct_unseen = 0
        loss_sum_unseen = 0.0
        with torch.no_grad():
            for batch in loader:
                if batch.env_id is None:
                    continue
                x = batch.x.to(device="cpu", dtype=torch.float32)
                xb = adapter_cpu(x) if adapter_cpu is not None else x
                y = env_y(batch.env_id)
                if cond == "pair":
                    cond_id = batch.pair_id.to(device="cpu", dtype=torch.long)
                    logits = probe(xb, cond_id)
                elif cond == "obj":
                    cond_id = batch.obj_id.to(device="cpu", dtype=torch.long)
                    logits = probe(xb, cond_id)
                else:
                    logits = probe(xb)
                loss_vec = F.cross_entropy(logits, y, reduction="none")
                pred = torch.argmax(logits, dim=1)
                eq = (pred == y)
                bsz = int(y.numel())
                total += bsz
                correct += int(eq.sum().item())
                loss_sum += float(loss_vec.mean().detach().cpu().item())

                if cond == "pair" and seen_pair_mask is not None:
                    # seen/unseen is relative to the *train* split pair support.
                    seen = seen_pair_mask[cond_id]
                    if bool(seen.any()):
                        total_seen += int(seen.sum().item())
                        correct_seen += int(eq[seen].sum().item())
                        loss_sum_seen += float(loss_vec[seen].mean().detach().cpu().item())
                    unseen = ~seen
                    if bool(unseen.any()):
                        total_unseen += int(unseen.sum().item())
                        correct_unseen += int(eq[unseen].sum().item())
                        loss_sum_unseen += float(loss_vec[unseen].mean().detach().cpu().item())

        if total <= 0:
            return None
        out_split: Dict[str, float] = {
            "acc": float(correct / total),
            "loss": float(loss_sum / max(total, 1)),
            "n": float(total),
        }

        if cond == "pair" and seen_pair_mask is not None:
            if total_seen > 0:
                out_split.update(
                    {
                        "acc_seen_pairs": float(correct_seen / total_seen),
                        "loss_seen_pairs": float(loss_sum_seen / max(total_seen, 1)),
                        "n_seen_pairs": float(total_seen),
                    }
                )
            if total_unseen > 0:
                out_split.update(
                    {
                        "acc_unseen_pairs": float(correct_unseen / total_unseen),
                        "loss_unseen_pairs": float(loss_sum_unseen / max(total_unseen, 1)),
                        "n_unseen_pairs": float(total_unseen),
                    }
                )
        return out_split

    out: Dict[str, Any] = {
        "n_envs": int(n_envs),
        "env_ids": [int(x) for x in unique_env.detach().cpu().tolist()],
        "probe": {
            "type": "ConditionalEnvProbe" if cond in {"pair", "obj"} else "EnvProbe",
            "hidden_dim": int(env_probe_hidden_dim),
            "condition_on": cond,
            "condition_dim": int(cond_dim_eff) if cond in {"pair", "obj"} else 0,
            "epochs": int(epochs),
            "lr": float(lr),
        },
        "splits": {},
    }

    # Majority-class baseline for context (computed over *train* split).
    try:
        train_idx = dataset.split_indices("train").detach().cpu().to(dtype=torch.long)
        y_train = env_y(env_ids_all[train_idx])
        binc = torch.bincount(y_train, minlength=n_envs)
        out["majority_train_acc"] = float((binc.max().item()) / max(int(y_train.numel()), 1))
    except Exception:
        out["majority_train_acc"] = None

    for split in ["train", "val", "test", "ood_test"]:
        out_split = eval_split(split)
        if out_split is not None:
            out["splits"][str(split)] = out_split

    return out
