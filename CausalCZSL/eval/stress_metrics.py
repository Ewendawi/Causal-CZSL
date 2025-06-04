from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np


class StressMetricsError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_env_tag_from_env_csv(env_csv: Path) -> Optional[str]:
    stem = env_csv.stem
    prefix = "env_ids_"
    if stem.startswith(prefix) and len(stem) > len(prefix):
        return stem[len(prefix) :]
    return None


@dataclass(frozen=True)
class BiasSplitMetadata:
    path: str
    sha256: str
    seed: Optional[int]
    config: Dict[str, Any]
    env_csv: Optional[str]
    index_csv: Optional[str]
    env_tag: Optional[str]
    env_manifest: Optional[Dict[str, Any]]


def load_bias_split_json(path: Path) -> Tuple[Dict[int, str], BiasSplitMetadata]:
    path = Path(path)
    if not path.exists():
        raise StressMetricsError(f"bias split json does not exist: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    splits = obj.get("splits")
    if not isinstance(splits, dict):
        raise StressMetricsError(f"bias split json missing 'splits' dict: {path}")

    split_by_sample_id: Dict[int, str] = {}
    for k, v in splits.items():
        split_by_sample_id[int(k)] = str(v)

    env_csv = obj.get("env_csv")
    env_tag = infer_env_tag_from_env_csv(Path(env_csv)) if env_csv else None
    env_manifest = None
    if env_csv and env_tag:
        p = Path(env_csv)
        manifest_path = p.parent / f"manifest_{env_tag}.json"
        if manifest_path.exists():
            try:
                env_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                env_manifest = None

    meta = BiasSplitMetadata(
        path=str(path),
        sha256=file_sha256(path),
        seed=int(obj["seed"]) if "seed" in obj and obj["seed"] is not None else None,
        config=dict(obj.get("config") or {}),
        env_csv=str(env_csv) if env_csv is not None else None,
        index_csv=str(obj.get("index_csv")) if obj.get("index_csv") is not None else None,
        env_tag=str(env_tag) if env_tag is not None else None,
        env_manifest=env_manifest,
    )
    return split_by_sample_id, meta


def align_bias_split_to_rows(
    *,
    sample_ids_in_use: np.ndarray,
    split_by_sample_id: Mapping[int, str],
    default: str = "dropped",
) -> np.ndarray:
    sample_ids_in_use = np.asarray(sample_ids_in_use, dtype=np.int64).reshape(-1)
    out = np.empty((int(sample_ids_in_use.shape[0]),), dtype=object)
    for i, sid in enumerate(sample_ids_in_use.tolist()):
        out[i] = str(split_by_sample_id.get(int(sid), default))
    return out


def basic_bias_split_counts(split_names: np.ndarray) -> Dict[str, int]:
    split_names = np.asarray(split_names, dtype=object).reshape(-1)
    keys = ["train", "val", "id_test", "ood_test", "dropped"]
    return {k: int(np.sum(split_names == k)) for k in keys}

