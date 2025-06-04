from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Literal, Mapping

import numpy as np

SplitFormat = Literal["split_csv", "bias_split_json"]


@dataclass(frozen=True)
class Split:
    """Per-sample split labels aligned to a specific sample_id order."""

    labels: np.ndarray
    sample_ids: np.ndarray
    format: SplitFormat
    source_path: str
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        labels = np.asarray(self.labels, dtype=object).reshape(-1)
        sample_ids = np.asarray(self.sample_ids, dtype=np.int64).reshape(-1)
        if int(labels.shape[0]) != int(sample_ids.shape[0]):
            raise ValueError("Split.labels and Split.sample_ids must have the same length")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "sample_ids", sample_ids)

    @property
    def n(self) -> int:
        return int(self.sample_ids.shape[0])

    @property
    def is_bias_split(self) -> bool:
        return self.format == "bias_split_json"

    def counts(self) -> Dict[str, int]:
        labels = np.asarray(self.labels, dtype=object).reshape(-1)
        keys = sorted({str(x) for x in labels.tolist()})
        return {k: int(np.sum(labels == k)) for k in keys}

    def to_ids(
        self,
        mapping: Mapping[str, int],
        *,
        on_unknown: Literal["error", "use_default"] = "error",
        default: int = -1,
    ) -> np.ndarray:
        labels = np.asarray(self.labels, dtype=object).reshape(-1)
        out = np.empty((int(labels.shape[0]),), dtype=np.int64)
        for i, raw in enumerate(labels.tolist()):
            key = str(raw)
            if key in mapping:
                out[i] = int(mapping[key])
                continue
            if on_unknown == "use_default":
                out[i] = int(default)
                continue
            raise ValueError(f"Unknown split label: {key!r}")
        return out


def _file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bias_split_json(path: Path) -> tuple[Dict[int, str], Dict[str, Any]]:
    """Load a bias split JSON: returns (split_by_sample_id, meta)."""
    import json

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"bias split json does not exist: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    splits = obj.get("splits")
    if not isinstance(splits, dict):
        raise ValueError(f"bias split json missing 'splits' dict: {path}")

    split_by_sample_id: Dict[int, str] = {}
    for k, v in splits.items():
        split_by_sample_id[int(k)] = str(v)

    meta: Dict[str, Any] = {
        "path": str(path),
        "sha256": _file_sha256(path),
        "seed": int(obj["seed"]) if "seed" in obj and obj["seed"] is not None else None,
        "config": dict(obj.get("config") or {}),
        "env_csv": str(obj.get("env_csv")) if obj.get("env_csv") is not None else None,
        "index_csv": str(obj.get("index_csv")) if obj.get("index_csv") is not None else None,
    }
    return split_by_sample_id, meta

