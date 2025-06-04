from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import numpy as np

from CausalCZSL.features.index import MitStatesIndexRow

SplitStrategy = Literal["by_pair", "by_sample"]
SplitName = Literal["train", "val", "test"]


@dataclass(frozen=True)
class SplitSpec:
    strategy: SplitStrategy = "by_pair"
    seed: int = 0
    val_frac: float = 0.1
    test_frac: float = 0.1


def _ensure_frac_ok(val_frac: float, test_frac: float) -> Tuple[float, float]:
    val_frac = float(val_frac)
    test_frac = float(test_frac)
    if not (0.0 <= val_frac < 1.0) or not (0.0 <= test_frac < 1.0) or (val_frac + test_frac) >= 1.0:
        raise ValueError(f"Invalid split fracs: val={val_frac} test={test_frac} (require val+test < 1)")
    return val_frac, test_frac


def _stable_u01(key: str, *, seed: int) -> float:
    payload = f"{seed}|{key}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    x = int.from_bytes(digest[:8], "big", signed=False)
    return x / float(2**64)


def assign_splits(rows: List[MitStatesIndexRow], spec: SplitSpec) -> Tuple[np.ndarray, Dict[str, object]]:
    """Assign deterministic splits for each sample in index order."""
    val_frac, test_frac = _ensure_frac_ok(spec.val_frac, spec.test_frac)

    if spec.strategy == "by_pair":
        keys = [r.pair for r in rows]
    elif spec.strategy == "by_sample":
        keys = [r.image_path for r in rows]
    else:
        raise ValueError(f"Unsupported split strategy: {spec.strategy}")

    uniq_keys = sorted(set(keys))
    key_to_split: Dict[str, SplitName] = {}
    test_thr = test_frac
    val_thr = test_frac + val_frac
    for k in uniq_keys:
        u = _stable_u01(k, seed=int(spec.seed))
        if u < test_thr:
            key_to_split[k] = "test"
        elif u < val_thr:
            key_to_split[k] = "val"
        else:
            key_to_split[k] = "train"

    splits = np.array([key_to_split[k] for k in keys], dtype=object)
    counts = {s: int(np.sum(splits == s)) for s in ("train", "val", "test")}
    if counts["train"] == 0:
        splits[:] = "train"
        counts = {s: int(np.sum(splits == s)) for s in ("train", "val", "test")}

    meta: Dict[str, object] = {
        "strategy": spec.strategy,
        "seed": int(spec.seed),
        "val_frac": float(val_frac),
        "test_frac": float(test_frac),
        "n_keys": int(len(uniq_keys)),
        "split_counts": counts,
    }
    return splits, meta


def write_split_csv(
    out_csv: Path,
    rows: List[MitStatesIndexRow],
    splits: Iterable[str],
    *,
    key_column: Optional[str] = None,
) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    splits_list = list(splits)
    if len(splits_list) != len(rows):
        raise ValueError(f"splits length {len(splits_list)} != rows length {len(rows)}")

    fieldnames = ["sample_id", "split"]
    if key_column:
        fieldnames.append(key_column)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for r, s in zip(rows, splits_list):
            row = {"sample_id": int(r.sample_id), "split": str(s)}
            if key_column == "pair":
                row["pair"] = r.pair
            elif key_column == "image_path":
                row["image_path"] = r.image_path
            w.writerow(row)
    return out_csv


def load_split_csv(split_csv: Path, *, n_samples: int) -> np.ndarray:
    """Load split labels indexed by sample_id into an array of length n_samples.

    If split_csv contains rows for sample_ids >= n_samples (e.g. training with --limit),
    they are ignored, but sample_ids [0..n_samples-1] must be fully covered exactly once.
    """
    splits = np.array([""] * n_samples, dtype=object)
    seen = np.zeros((n_samples,), dtype=bool)

    with split_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "sample_id" not in (reader.fieldnames or []) or "split" not in (reader.fieldnames or []):
            raise ValueError("split.csv must contain columns: sample_id, split")
        for row in reader:
            sid = int(row["sample_id"])
            if sid < 0:
                raise ValueError(f"sample_id out of range: {sid} (n_samples={n_samples})")
            if sid >= n_samples:
                continue
            if seen[sid]:
                raise ValueError(f"duplicate sample_id in split.csv: {sid}")
            s = str(row["split"])
            if s not in {"train", "val", "test"}:
                raise ValueError(f"invalid split value: {s} (expected train/val/test)")
            splits[sid] = s
            seen[sid] = True

    if not bool(np.all(seen)):
        missing = np.flatnonzero(~seen)
        preview = ", ".join(str(int(x)) for x in missing[:10])
        raise ValueError(f"split.csv missing {len(missing)} sample_id rows (e.g. {preview})")

    return splits


def load_split_csv_as_dict(split_csv: Path) -> Dict[int, str]:
    """Load split labels keyed by sample_id.

    Unlike `load_split_csv`, this does not assume sample_ids cover a dense [0..n_samples-1] range.
    """
    out: Dict[int, str] = {}
    with Path(split_csv).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "sample_id" not in (reader.fieldnames or []) or "split" not in (reader.fieldnames or []):
            raise ValueError("split.csv must contain columns: sample_id, split")
        for row in reader:
            sid = int(row["sample_id"])
            if sid in out:
                raise ValueError(f"duplicate sample_id in split.csv: {sid}")
            s = str(row["split"])
            if s not in {"train", "val", "test"}:
                raise ValueError(f"invalid split value: {s} (expected train/val/test)")
            out[int(sid)] = s
    return out
