from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Set, Tuple

import numpy as np

from CausalCZSL.features.index import load_mit_states_index
from CausalCZSL.splits.bias_split import BiasSplitError, read_env_ids


class SplitVerificationError(RuntimeError):
    pass


@dataclass(frozen=True)
class VerificationResult:
    n_pairs_with_ood: int
    n_pairs_violating_disjointness: int
    n_pairs_violating_min_counts: int


def _read_split_json(path: Path) -> Dict[int, str]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    splits = obj.get("splits")
    if not isinstance(splits, dict):
        raise SplitVerificationError(f"split json missing 'splits' dict: {path}")
    out: Dict[int, str] = {}
    for k, v in splits.items():
        out[int(k)] = str(v)
    return out


def _format_table(rows: list[dict[str, Any]], *, headers: list[str], max_rows: int = 50) -> str:
    if not rows:
        return ""
    rows = rows[: int(max_rows)]
    widths = {h: len(h) for h in headers}
    for r in rows:
        for h in headers:
            widths[h] = max(widths[h], len(str(r.get(h, ""))))
    sep = " | "
    header_line = sep.join(h.ljust(widths[h]) for h in headers)
    bar = sep.join("-" * widths[h] for h in headers)
    body = "\n".join(sep.join(str(r.get(h, "")).ljust(widths[h]) for h in headers) for r in rows)
    return f"{header_line}\n{bar}\n{body}\n"


def verify_bias_split(
    *,
    split_json: Path,
    index_csv: Path,
    env_csv: Path,
    min_train_per_pair: int,
    min_ood_per_pair: int,
) -> VerificationResult:
    if int(min_train_per_pair) <= 0 or int(min_ood_per_pair) <= 0:
        raise ValueError("min_train_per_pair and min_ood_per_pair must be positive")

    rows = load_mit_states_index(index_csv)
    env_by_sid = read_env_ids(env_csv)
    split_by_sid = _read_split_json(split_json)

    sid_to_pair = {int(r.sample_id): int(r.pair_id) for r in rows}

    # Build per-pair env sets and counts for train vs ood.
    pair_train_envs: Dict[int, Set[int]] = {}
    pair_ood_envs: Dict[int, Set[int]] = {}
    pair_train_counts: Dict[int, int] = {}
    pair_ood_counts: Dict[int, int] = {}

    for sid_str, split in split_by_sid.items():
        sid = int(sid_str)
        if sid not in sid_to_pair:
            continue
        if sid not in env_by_sid:
            raise BiasSplitError(f"env CSV missing sample_id {sid}")
        pid = int(sid_to_pair[sid])
        cid = int(env_by_sid[sid])
        if split == "train":
            pair_train_envs.setdefault(pid, set()).add(cid)
            pair_train_counts[pid] = int(pair_train_counts.get(pid, 0)) + 1
        elif split == "ood_test":
            pair_ood_envs.setdefault(pid, set()).add(cid)
            pair_ood_counts[pid] = int(pair_ood_counts.get(pid, 0)) + 1

    pairs_with_ood = sorted(pair_ood_counts.keys())
    disjoint_violations: list[dict[str, Any]] = []
    count_violations: list[dict[str, Any]] = []

    for pid in pairs_with_ood:
        train_envs = pair_train_envs.get(pid, set())
        ood_envs = pair_ood_envs.get(pid, set())
        inter = sorted(train_envs.intersection(ood_envs))
        if inter:
            disjoint_violations.append(
                {
                    "pair_id": int(pid),
                    "train_envs": ",".join(str(e) for e in sorted(train_envs)),
                    "ood_envs": ",".join(str(e) for e in sorted(ood_envs)),
                    "intersection": ",".join(str(e) for e in inter),
                }
            )

        n_train = int(pair_train_counts.get(pid, 0))
        n_ood = int(pair_ood_counts.get(pid, 0))
        if n_train < int(min_train_per_pair) or n_ood < int(min_ood_per_pair):
            count_violations.append(
                {
                    "pair_id": int(pid),
                    "n_train": int(n_train),
                    "n_ood": int(n_ood),
                    "min_train": int(min_train_per_pair),
                    "min_ood": int(min_ood_per_pair),
                }
            )

    if disjoint_violations or count_violations:
        msg = "[verify] bias split verification failed.\n"
        if disjoint_violations:
            msg += "\nDisjointness violations:\n"
            msg += _format_table(
                disjoint_violations,
                headers=["pair_id", "train_envs", "ood_envs", "intersection"],
            )
        if count_violations:
            msg += "\nMin-count violations:\n"
            msg += _format_table(count_violations, headers=["pair_id", "n_train", "n_ood", "min_train", "min_ood"])
        raise SplitVerificationError(msg)

    return VerificationResult(
        n_pairs_with_ood=int(len(pairs_with_ood)),
        n_pairs_violating_disjointness=0,
        n_pairs_violating_min_counts=0,
    )

