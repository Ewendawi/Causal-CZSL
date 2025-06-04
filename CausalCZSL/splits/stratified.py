from __future__ import annotations

from typing import Dict

import numpy as np


def _allocate_split_budgets(counts: Dict[str, int], total: int) -> Dict[str, int]:
    keys = [k for k in ("train", "val", "test") if counts.get(k, 0) > 0]
    if not keys:
        return {k: 0 for k in ("train", "val", "test")}
    denom = float(sum(counts[k] for k in keys))
    raw = {k: (total * counts[k] / denom) for k in keys}
    base = {k: int(np.floor(raw[k])) for k in keys}
    rem = int(total - sum(base.values()))
    order = sorted(keys, key=lambda k: (raw[k] - base[k]), reverse=True)
    for i in range(rem):
        base[order[i % len(order)]] += 1
    return {k: int(base.get(k, 0)) for k in ("train", "val", "test")}


def _round_robin_take(groups: Dict[int, np.ndarray], *, target: int, rng: np.random.Generator) -> np.ndarray:
    if target <= 0 or not groups:
        return np.empty((0,), dtype=np.int64)
    keys = list(groups.keys())
    rng.shuffle(keys)
    shuffled = {k: rng.permutation(groups[k]) for k in keys}
    ptr = {k: 0 for k in keys}
    out: list[int] = []
    while len(out) < target:
        progressed = False
        for k in keys:
            p = ptr[k]
            arr = shuffled[k]
            if p < arr.size:
                out.append(int(arr[p]))
                ptr[k] = p + 1
                progressed = True
                if len(out) >= target:
                    break
        if not progressed:
            break
    return np.asarray(out, dtype=np.int64)


def select_stratified_indices(
    *,
    pair_ids_full: np.ndarray,
    splits_full: np.ndarray,
    limit: int,
    seed: int,
) -> np.ndarray:
    """Select `limit` indices stratified by (split, pair_id).

    This avoids `first N` artifacts when the index is sorted/grouped.
    """
    pair_ids_full = np.asarray(pair_ids_full, dtype=np.int64)
    splits_full = np.asarray(splits_full)
    n = int(pair_ids_full.shape[0])
    if int(splits_full.shape[0]) != n:
        raise ValueError("pair_ids_full and splits_full must have the same length")
    limit = int(min(max(limit, 0), n))
    if limit == 0:
        return np.empty((0,), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    counts = {s: int(np.sum(splits_full == s)) for s in ("train", "val", "test")}
    budgets = _allocate_split_budgets(counts, total=limit)

    selected_parts: list[np.ndarray] = []
    for split_name in ("train", "val", "test"):
        budget = int(budgets.get(split_name, 0))
        if budget <= 0:
            continue
        idx = np.flatnonzero(splits_full == split_name).astype(np.int64, copy=False)
        if idx.size <= budget:
            selected_parts.append(idx)
            continue
        groups: Dict[int, list[int]] = {}
        for j in idx.tolist():
            pid = int(pair_ids_full[int(j)])
            groups.setdefault(pid, []).append(int(j))
        groups_np = {pid: np.asarray(v, dtype=np.int64) for pid, v in groups.items()}
        picked = _round_robin_take(groups_np, target=budget, rng=rng)
        selected_parts.append(picked)

    sel = np.concatenate(selected_parts, axis=0) if selected_parts else np.empty((0,), dtype=np.int64)
    if sel.size < limit:
        all_idx = np.arange(n, dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        mask[sel] = False
        pool = all_idx[mask]
        need = int(limit - sel.size)
        extra = rng.choice(pool, size=min(need, int(pool.size)), replace=False).astype(np.int64, copy=False)
        sel = np.concatenate([sel, extra], axis=0)

    rng.shuffle(sel)
    return sel[:limit]

