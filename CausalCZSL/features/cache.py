from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


class FeatureCacheError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def collect_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    return versions


@dataclass(frozen=True)
class CacheSpec:
    dataset: str
    index_sha256: str
    seed: int
    backbone_name: str
    backend: str
    preprocess: str
    embedding_dim: int
    dtype: str


def cache_paths(cache_dir: Path) -> Tuple[Path, Path]:
    return cache_dir / "embeddings.npy", cache_dir / "metadata.json"


def read_metadata(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise FeatureCacheError(f"Missing cache metadata: {path}") from e
    except json.JSONDecodeError as e:
        raise FeatureCacheError(f"Corrupt cache metadata JSON: {path}") from e


def write_metadata(path: Path, metadata: Dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_cache(cache_dir: Path, spec: CacheSpec, n_samples: int) -> Tuple[bool, str]:
    embeddings_path, metadata_path = cache_paths(cache_dir)
    if not embeddings_path.exists() or not metadata_path.exists():
        return False, "missing files"

    try:
        metadata = read_metadata(metadata_path)
    except FeatureCacheError as e:
        return False, str(e)

    if int(metadata.get("schema_version", 0)) != 1:
        return False, "unsupported schema_version"

    if metadata.get("dataset") != spec.dataset:
        return False, "dataset mismatch"
    if metadata.get("index_sha256") != spec.index_sha256:
        return False, "index hash mismatch"
    if int(metadata.get("seed", -1)) != spec.seed:
        return False, "seed mismatch"

    backbone = metadata.get("backbone") or {}
    if backbone.get("name") != spec.backbone_name or backbone.get("backend") != spec.backend:
        return False, "backbone mismatch"
    if metadata.get("preprocess") != spec.preprocess:
        return False, "preprocess mismatch"
    if int(metadata.get("embedding_dim", -1)) != spec.embedding_dim:
        return False, "embedding_dim mismatch"
    if metadata.get("dtype") != spec.dtype:
        return False, "dtype mismatch"
    if int(metadata.get("n_samples", -1)) != n_samples:
        return False, "n_samples mismatch"

    try:
        arr = np.load(embeddings_path, mmap_mode="r")
    except Exception as e:  # noqa: BLE001 - treat as corruption
        return False, f"cannot load embeddings.npy: {e}"

    if tuple(arr.shape) != (n_samples, spec.embedding_dim):
        return False, "array shape mismatch"

    expected_sha = ((metadata.get("files") or {}).get("embeddings_sha256")) or ""
    if not expected_sha:
        return False, "missing embeddings checksum"
    actual_sha = file_sha256(embeddings_path)
    if actual_sha != expected_sha:
        return False, "embeddings checksum mismatch"

    return True, "ok"


def write_cache(
    cache_dir: Path,
    spec: CacheSpec,
    *,
    embeddings: np.ndarray,
    index_csv: Path,
    n_forward_passes: int,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path, metadata_path = cache_paths(cache_dir)

    if embeddings.dtype.name != spec.dtype:
        raise FeatureCacheError(f"Expected dtype {spec.dtype}, got {embeddings.dtype.name}")
    if embeddings.ndim != 2 or embeddings.shape[1] != spec.embedding_dim:
        raise FeatureCacheError(
            f"Expected embeddings shape [N, {spec.embedding_dim}], got {tuple(embeddings.shape)}"
        )

    np.save(embeddings_path, embeddings)
    emb_sha = file_sha256(embeddings_path)

    metadata: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now_iso(),
        "dataset": spec.dataset,
        "index_csv": str(index_csv),
        "index_sha256": spec.index_sha256,
        "seed": spec.seed,
        "n_samples": int(embeddings.shape[0]),
        "embedding_dim": spec.embedding_dim,
        "dtype": spec.dtype,
        "backbone": {"name": spec.backbone_name, "backend": spec.backend},
        "preprocess": spec.preprocess,
        "versions": collect_versions(),
        "forward_passes": int(n_forward_passes),
        "files": {"embeddings_npy": embeddings_path.name, "embeddings_sha256": emb_sha},
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    write_metadata(metadata_path, metadata)

