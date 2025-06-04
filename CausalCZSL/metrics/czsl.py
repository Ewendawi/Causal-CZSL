from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from CausalCZSL.models.czsl_baseline import CZSLBaseline

def _harmonic_mean(seen_acc: torch.Tensor, unseen_acc: torch.Tensor) -> torch.Tensor:
    seen_acc = seen_acc.to(dtype=torch.float64)
    unseen_acc = unseen_acc.to(dtype=torch.float64)
    denom = seen_acc + unseen_acc
    out = torch.zeros_like(denom, dtype=torch.float64)
    ok = denom > 0
    out[ok] = (2.0 * seen_acc[ok] * unseen_acc[ok]) / denom[ok]
    return out


def _auc_trapezoid(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.to(dtype=torch.float64).reshape(-1)
    y = y.to(dtype=torch.float64).reshape(-1)
    if int(x.numel()) < 2:
        return 0.0
    xs, order = torch.sort(x, stable=True)
    ys = y.index_select(0, order)
    dx = xs[1:] - xs[:-1]
    return float(torch.sum(dx * (ys[:-1] + ys[1:]) * 0.5).item())


def _cross_entropy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    logits = logits.to(dtype=torch.float32)
    y = y.to(dtype=torch.long)
    return float(F.cross_entropy(logits, y).item())


def _topk_pred(logits: torch.Tensor, k: int) -> torch.Tensor:
    logits = logits.to(dtype=torch.float32)
    b, p = logits.shape
    kk = int(min(max(int(k), 1), int(p)))
    if kk == 1:
        return torch.argmax(logits, dim=1).reshape(int(b), 1).to(dtype=torch.long)
    return torch.topk(logits, k=kk, dim=1).indices.to(dtype=torch.long)


def _macro_top1_from_counts(correct: torch.Tensor, total: torch.Tensor) -> Tuple[float, float, float]:
    correct = correct.to(dtype=torch.float64)
    total = total.to(dtype=torch.float64)
    ok = total > 0
    if not bool(torch.any(ok).item()):
        return 0.0, 0.0, 0.0
    
    mean = float(torch.mean(correct[ok] / total[ok]).item())
    std = float(torch.std(correct[ok] / total[ok]).item())
    median = float(torch.median(correct[ok] / total[ok]).item())
    return mean, std, median


@dataclass(frozen=True)
class CZSLClassificationReport:
    top1: float
    loss: float
    topk: Dict[str, float]
    pair_macro_top1: float
    pair_macro_top1_std: float
    pair_macro_top1_median: float
    attr_top1: float
    obj_top1: float
    totals: Dict[str, int]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "top1": float(self.top1),
            "loss": float(self.loss),
            "topk": {str(k): float(v) for k, v in (self.topk or {}).items()},
            "pair_macro_top1": float(self.pair_macro_top1),
            "attr_top1": float(self.attr_top1),
            "obj_top1": float(self.obj_top1),
            "totals": {str(k): int(v) for k, v in (self.totals or {}).items()},
        }


def evaluate_czsl_classification(
    model: CZSLBaseline,
    image_embeddings: torch.Tensor,
    pair_ids_true: torch.Tensor,
    pair_attr_ids: torch.Tensor,
    pair_obj_ids: torch.Tensor,
    *,
    topk: Sequence[int] = (1, 5, 10),
    batch_size: int = 512,
    desc: str = "Evaluating",
) -> Dict[str, Any]:
    """Evaluate pair classification metrics.

    - `top1` is closed-world over all pairs.
    - `pair_macro_top1` is macro-averaged top1 across pair classes.
    - `attr_top1`/`obj_top1` are component accuracies induced by predicted pairs.
    """
    device = model.device
    x = image_embeddings.to(device=device, dtype=torch.float32)
    y = pair_ids_true.to(device=device, dtype=torch.long)
    n = int(x.shape[0])

    pair_attr_ids_t = pair_attr_ids.to(device=device, dtype=torch.long).reshape(-1)
    pair_obj_ids_t = pair_obj_ids.to(device=device, dtype=torch.long).reshape(-1)
    p = int(pair_attr_ids_t.shape[0])
    if int(pair_obj_ids_t.shape[0]) != p:
        raise ValueError("pair_attr_ids and pair_obj_ids must have matching length (n_pairs)")
    if n and (int(y.min().item()) < 0 or int(y.max().item()) >= p):
        raise ValueError("pair_ids_true out of range for provided pair mappings")

    ks = tuple(sorted({int(k) for k in (topk or ()) if int(k) > 0})) or (1,)
    correct_topk = {k: 0 for k in ks}

    correct_top1 = 0
    total = 0
    losses: list[float] = []

    # For macro top1 over pairs.
    # Component accuracies from predicted pairs.
    correct_attr = 0
    correct_obj = 0

    per_pair_total_t = torch.zeros((p,), dtype=torch.long, device="cpu")
    per_pair_correct_t = torch.zeros((p,), dtype=torch.long, device="cpu")

    with torch.inference_mode():
        for i in tqdm(range(0, n, batch_size), total=(n + batch_size - 1) // batch_size, desc=desc):
            xb = x[i : i + batch_size]
            yb = y[i : i + batch_size]
            logits = model.logits(xb, pair_attr_ids_t, pair_obj_ids_t)  # [B,P]

            losses.append(_cross_entropy_from_logits(logits, yb))

            pred1 = torch.argmax(logits, dim=1).to(dtype=torch.long)
            ok1 = pred1 == yb
            correct_top1 += int(torch.sum(ok1).item())
            total += int(yb.shape[0])

            per_pair_total_t += torch.bincount(yb.detach().cpu(), minlength=p)
            per_pair_correct_t += torch.bincount(
                yb.detach().cpu(), weights=ok1.detach().cpu().to(dtype=torch.float32), minlength=p
            ).to(dtype=torch.long)

            attr_true = pair_attr_ids_t[yb]
            obj_true = pair_obj_ids_t[yb]
            attr_pred = pair_attr_ids_t[pred1]
            obj_pred = pair_obj_ids_t[pred1]
            correct_attr += int(torch.sum(attr_pred == attr_true).item())
            correct_obj += int(torch.sum(obj_pred == obj_true).item())

            for k in ks:
                topk_pred = _topk_pred(logits, k=k)  # [B,k]
                correct_topk[k] += int(torch.sum(torch.any(topk_pred == yb[:, None], dim=1)).item())

    topk_out = {str(k): (correct_topk[k] / max(total, 1)) for k in ks}
    top1 = correct_top1 / max(total, 1)
    loss = float(np.mean(losses) if losses else 0.0)

    pair_macro, pair_macro_std, pair_macro_median = _macro_top1_from_counts(per_pair_correct_t, per_pair_total_t)

    report = CZSLClassificationReport(
        top1=float(top1),
        loss=float(loss),
        topk=topk_out,
        pair_macro_top1=float(pair_macro),
        pair_macro_top1_std=float(pair_macro_std),
        pair_macro_top1_median=float(pair_macro_median),
        attr_top1=float(correct_attr / max(total, 1)),
        obj_top1=float(correct_obj / max(total, 1)),
        totals={
            "all": int(total),
        },
    )
    return report.as_dict()


def evaluate_gzsl_bias_sweep(
    model: CZSLBaseline,
    image_embeddings: torch.Tensor,
    pair_ids_true: torch.Tensor,
    pair_attr_ids: torch.Tensor,
    pair_obj_ids: torch.Tensor,
    *,
    pair_is_seen: torch.Tensor,
    bias_grid: torch.Tensor,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Evaluate generalized closed-world (seen/unseen) metrics with a calibrated bias sweep.

    `pair_is_seen[p]` defines whether class p is seen (typically: appears in training pairs).
    Bias sweep: logits[:, unseen_pairs] += bias.
    """
    device = model.device
    x = image_embeddings.to(device=device, dtype=torch.float32)
    y = pair_ids_true.to(device=device, dtype=torch.long).reshape(-1)
    pair_is_seen_t = pair_is_seen.to(device=device, dtype=torch.bool).reshape(-1)
    bias_grid_t = bias_grid.to(device=device, dtype=torch.float32).reshape(-1)

    n = int(x.shape[0])
    p = int(pair_is_seen_t.shape[0])
    pair_attr_ids_t = pair_attr_ids.to(device=device, dtype=torch.long).reshape(-1)
    pair_obj_ids_t = pair_obj_ids.to(device=device, dtype=torch.long).reshape(-1)
    if int(pair_attr_ids_t.shape[0]) != p or int(pair_obj_ids_t.shape[0]) != p:
        raise ValueError("pair_is_seen, pair_attr_ids, pair_obj_ids must have matching length (n_pairs)")

    seen_pairs = torch.nonzero(pair_is_seen_t, as_tuple=False).reshape(-1).to(dtype=torch.long)
    unseen_pairs = torch.nonzero(~pair_is_seen_t, as_tuple=False).reshape(-1).to(dtype=torch.long)

    t = int(bias_grid_t.shape[0])
    correct_seen = torch.zeros((t,), dtype=torch.long, device="cpu")
    correct_unseen = torch.zeros((t,), dtype=torch.long, device="cpu")
    total_seen = 0
    total_unseen = 0

    with torch.inference_mode():
        for i in tqdm(range(0, n, batch_size), total=(n + batch_size - 1) // batch_size, desc="Evaluating (GZSL)"):
            xb = x[i : i + batch_size]
            yb = y[i : i + batch_size]
            truth_seen = pair_is_seen_t[yb]
            total_seen += int(torch.sum(truth_seen).item())
            total_unseen += int(torch.sum(~truth_seen).item())

            logits = model.logits(xb, pair_attr_ids_t, pair_obj_ids_t)  # [B,P]

            if int(seen_pairs.numel()) > 0:
                seen_logits = logits.index_select(1, seen_pairs)
                seen_best_j = torch.argmax(seen_logits, dim=1)
                seen_best_score = seen_logits[torch.arange(seen_logits.shape[0], device=device), seen_best_j]
                pred_seen = seen_pairs[seen_best_j]
            else:
                seen_best_score = torch.full((logits.shape[0],), float("-inf"), device=device, dtype=torch.float32)
                pred_seen = torch.full((logits.shape[0],), -1, device=device, dtype=torch.long)

            if int(unseen_pairs.numel()) > 0:
                unseen_logits = logits.index_select(1, unseen_pairs)
                unseen_best_j = torch.argmax(unseen_logits, dim=1)
                unseen_best_score = unseen_logits[torch.arange(unseen_logits.shape[0], device=device), unseen_best_j]
                pred_unseen = unseen_pairs[unseen_best_j]
            else:
                unseen_best_score = torch.full((logits.shape[0],), float("-inf"), device=device, dtype=torch.float32)
                pred_unseen = torch.full((logits.shape[0],), -1, device=device, dtype=torch.long)

            delta = (seen_best_score - unseen_best_score).to(dtype=torch.float32)  # pick unseen iff bias > delta
            use_unseen = bias_grid_t[:, None] > delta[None, :]
            pred = torch.where(use_unseen, pred_unseen[None, :], pred_seen[None, :])  # [T,B]
            ok = pred == yb[None, :]

            correct_seen += torch.sum((ok & truth_seen[None, :]).to(dtype=torch.long), dim=1).detach().cpu()
            correct_unseen += torch.sum((ok & (~truth_seen)[None, :]).to(dtype=torch.long), dim=1).detach().cpu()

    denom_seen = float(max(total_seen, 1))
    denom_unseen = float(max(total_unseen, 1))
    denom_all = float(max(total_seen + total_unseen, 1))

    seen_acc = correct_seen.to(dtype=torch.float64) / denom_seen
    unseen_acc = correct_unseen.to(dtype=torch.float64) / denom_unseen
    overall_acc = (correct_seen + correct_unseen).to(dtype=torch.float64) / denom_all
    hm = _harmonic_mean(seen_acc, unseen_acc)

    best_idx = int(torch.argmax(hm).item()) if int(hm.numel()) else 0
    auc_su = _auc_trapezoid(seen_acc, unseen_acc)

    return {
        "bias_grid": bias_grid_t.detach().cpu().to(dtype=torch.float64).tolist(),
        "seen_acc": seen_acc.detach().cpu().tolist(),
        "unseen_acc": unseen_acc.detach().cpu().tolist(),
        "harmonic_mean": hm.detach().cpu().tolist(),
        "overall_acc": overall_acc.detach().cpu().tolist(),
        "totals": {"seen": int(total_seen), "unseen": int(total_unseen), "all": int(total_seen + total_unseen)},
        "auc_su": float(auc_su),
        "best_idx": int(best_idx),
        "best": {
            "bias": float(bias_grid_t[best_idx].item()) if int(bias_grid_t.numel()) else 0.0,
            "harmonic_mean": float(hm[best_idx].item()) if int(hm.numel()) else 0.0,
            "seen_acc": float(seen_acc[best_idx].item()) if int(seen_acc.numel()) else 0.0,
            "unseen_acc": float(unseen_acc[best_idx].item()) if int(unseen_acc.numel()) else 0.0,
            "overall_acc": float(overall_acc[best_idx].item()) if int(overall_acc.numel()) else 0.0,
        },
    }
