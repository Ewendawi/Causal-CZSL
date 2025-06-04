from __future__ import annotations

import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib

from CausalCZSL.features.cache import cache_paths, read_metadata
from CausalCZSL.features.index import load_mit_states_index


class EnvClusteringError(RuntimeError):
    pass


def _format_float_for_tag(x: float) -> str:
    # Keep filenames stable and shell-friendly.
    s = f"{float(x):.6g}"  # compact but deterministic-ish
    return s.replace("-", "m").replace(".", "p")


def residualize_embeddings_by_group_mean(
    embeddings: np.ndarray,
    group_ids: np.ndarray,
    *,
    alpha: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Residualize embeddings by subtracting a per-group mean.

    If alpha>0, apply shrinkage of each group mean toward the global mean:

    $$\mu_g = \frac{\sum_{i\in g} x_i + \alpha\,\mu}{n_g + \alpha}$$

    This is a simple way to avoid very small groups overfitting their own mean.
    """
    if embeddings.ndim != 2:
        raise EnvClusteringError(f"Expected embeddings with shape [N, D], got {tuple(embeddings.shape)}")
    if group_ids.ndim != 1:
        raise EnvClusteringError(f"Expected group_ids with shape [N], got {tuple(group_ids.shape)}")
    if int(group_ids.shape[0]) != int(embeddings.shape[0]):
        raise EnvClusteringError(
            f"group_ids length mismatch: {int(group_ids.shape[0])} vs embeddings N={int(embeddings.shape[0])}"
        )
    if alpha < 0:
        raise EnvClusteringError(f"alpha must be >= 0, got {alpha}")

    # Remap to [0..G-1] to avoid huge sparse bincounts.
    _, inv = np.unique(group_ids.astype(np.int64, copy=False), return_inverse=True)
    inv = inv.astype(np.int64, copy=False)
    n_groups = int(inv.max()) + 1 if inv.size else 0
    if n_groups <= 0:
        raise EnvClusteringError("No groups found to residualize")

    counts = np.bincount(inv, minlength=n_groups).astype(np.float64, copy=False)
    if np.any(counts <= 0):
        raise EnvClusteringError("Found empty group after remapping (unexpected)")

    sums = np.zeros((n_groups, int(embeddings.shape[1])), dtype=np.float64)
    np.add.at(sums, inv, embeddings.astype(np.float64, copy=False))
    global_mean = np.mean(embeddings.astype(np.float64, copy=False), axis=0)

    if float(alpha) > 0.0:
        means = (sums + float(alpha) * global_mean[None, :]) / (counts[:, None] + float(alpha))
    else:
        means = sums / counts[:, None]

    residual = embeddings.astype(np.float64, copy=False) - means[inv]
    info = {
        "n_groups": float(n_groups),
        "min_group_count": float(np.min(counts)),
        "max_group_count": float(np.max(counts)),
        "alpha": float(alpha),
    }
    return residual.astype(np.float32, copy=False), info


def _as_list(x: int | Iterable[int]) -> List[int]:
    if isinstance(x, int):
        return [int(x)]
    return [int(v) for v in x]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class EnvClusterRunInfo:
    seed: int
    pca_dim: int
    k: int
    pca_variance_explained_ratio_sum: float
    kmeans_inertia: float


def load_features_from_cache(cache_dir: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    embeddings_path, metadata_path = cache_paths(cache_dir)
    metadata = read_metadata(metadata_path)
    try:
        embeddings = np.load(embeddings_path)
    except Exception as e:  # noqa: BLE001
        raise EnvClusteringError(f"Failed to load embeddings from {embeddings_path}: {e}") from e

    return embeddings, metadata


def cluster_env(
    embeddings: np.ndarray,
    *,
    pca_dim: int,
    k: int,
    seed: int,
) -> Tuple[np.ndarray, EnvClusterRunInfo, Any, Any]:
    if embeddings.ndim != 2:
        raise EnvClusteringError(f"Expected embeddings with shape [N, D], got {tuple(embeddings.shape)}")
    n_samples, embedding_dim = int(embeddings.shape[0]), int(embeddings.shape[1])
    if n_samples <= 0 or embedding_dim <= 0:
        raise EnvClusteringError(f"Invalid embeddings shape {tuple(embeddings.shape)}")

    if pca_dim <= 0:
        raise EnvClusteringError(f"pca_dim must be positive, got {pca_dim}")
    if pca_dim > min(n_samples, embedding_dim):
        raise EnvClusteringError(
            f"pca_dim must be <= min(n_samples, embedding_dim) = {min(n_samples, embedding_dim)}, got {pca_dim}"
        )
    if k <= 1:
        raise EnvClusteringError(f"k must be >= 2, got {k}")
    if k > n_samples:
        raise EnvClusteringError(f"k must be <= n_samples ({n_samples}), got {k}")


    pca = PCA(n_components=int(pca_dim), svd_solver="full")
    z = pca.fit_transform(embeddings.astype(np.float64, copy=False))
    var_sum = float(np.sum(pca.explained_variance_ratio_))

    kmeans = KMeans(
        n_clusters=int(k),
        random_state=int(seed),
        n_init=10,
        algorithm="lloyd",
    )
    labels = kmeans.fit_predict(z)
    inertia = float(kmeans.inertia_)

    info = EnvClusterRunInfo(
        seed=int(seed),
        pca_dim=int(pca_dim),
        k=int(k),
        pca_variance_explained_ratio_sum=var_sum,
        kmeans_inertia=inertia,
    )
    return labels.astype(np.int64, copy=False), info, pca, kmeans


def write_env_artifacts(
    out_dir: Path,
    *,
    sample_ids: np.ndarray,
    env_labels: np.ndarray,
    run_info: EnvClusterRunInfo,
    feature_cache_dir: Path,
    feature_cache_metadata: Dict[str, Any],
    index_csv_used: Path,
    index_sha256_used: str,
    pca_model: Any,
    kmeans_model: Any,
    tag: str,
    preprocess: Dict[str, Any] | None = None,
) -> Dict[str, Path]:

    out_dir = out_dir / f"{tag}"

    out_dir.mkdir(parents=True, exist_ok=True)

    env_ids_csv = out_dir / f"env_ids_{tag}.csv"
    with env_ids_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "env_cluster"], lineterminator="\n")
        writer.writeheader()
        for sid, env in zip(sample_ids.tolist(), env_labels.tolist(), strict=True):
            writer.writerow({"sample_id": int(sid), "env_cluster": int(env)})

    pca_path = out_dir / f"pca_{tag}.joblib"
    kmeans_path = out_dir / f"kmeans_{tag}.joblib"
    joblib.dump(pca_model, pca_path)
    joblib.dump(kmeans_model, kmeans_path)

    feature_embeddings_path, feature_metadata_path = cache_paths(feature_cache_dir)
    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "created_utc": _utc_now_iso(),
        "seed": int(run_info.seed),
        "pca": {
            "dim": int(run_info.pca_dim),
            "variance_explained_ratio_sum": float(run_info.pca_variance_explained_ratio_sum),
        },
        "kmeans": {"k": int(run_info.k), "inertia": float(run_info.kmeans_inertia)},
        "features": {
            "index_sha256": str(index_sha256_used),
            "embeddings_sha256": str(((feature_cache_metadata.get("files") or {}).get("embeddings_sha256")) or ""),
        },
        "outputs": {
            "env_ids_csv": env_ids_csv.name,
            "env_ids_sha256": _file_sha256(env_ids_csv),
            "pca_model": pca_path.name,
            "kmeans_model": kmeans_path.name,
        },
        "n_samples": int(len(sample_ids)),
        "embedding_dim": int(feature_cache_metadata.get("embedding_dim", -1)),
        "preprocess": preprocess or {},
        "versions": {"sklearn": _safe_version("sklearn")},
    }

    manifest_path = out_dir / f"manifest_{tag}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "env_ids_csv": env_ids_csv,
        "pca_model": pca_path,
        "kmeans_model": kmeans_path,
        "manifest_json": manifest_path,
    }


def _safe_version(module_name: str) -> str:
    try:
        mod = sys.modules.get(module_name)
        if mod is None:
            mod = __import__(module_name)  # noqa: WPS421
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def cluster_env_from_feature_cache(
    *,
    feature_cache_dir: Path,
    out_dir: Path,
    index_csv: Path,
    pca_dims: int | Iterable[int] = (128,),
    ks: int | Iterable[int] = (15,),
    seed: int = 0,
    residualize_by: str | None = None,
    residualize_alpha: float = 0.0,
) -> Dict[Tuple[int, int], Dict[str, Path]]:
    embeddings, feature_meta = load_features_from_cache(feature_cache_dir)
    index_path = index_csv
    if not index_path.exists():
        raise EnvClusteringError(f"index_csv does not exist: {index_path}")

    expected_sha = str(feature_meta.get("index_sha256") or "")
    if expected_sha:
        actual_sha = _file_sha256(index_path)
        if actual_sha != expected_sha:
            raise EnvClusteringError(
                "Provided index_csv does not match the feature cache index. "
                f"expected_sha256={expected_sha} actual_sha256={actual_sha}"
            )
    else:
        actual_sha = _file_sha256(index_path)

    rows = load_mit_states_index(index_path)
    if len(rows) != int(embeddings.shape[0]):
        raise EnvClusteringError(
            f"Index/feature length mismatch: index has {len(rows)} rows but embeddings has {embeddings.shape[0]}"
        )
    sample_ids = np.array([r.sample_id for r in rows], dtype=np.int64)

    residualize_by_norm = (residualize_by or "").strip().lower() or None
    preprocess: Dict[str, Any] = {}
    if residualize_by_norm and residualize_by_norm != "none":
        if residualize_by_norm not in {"attr", "obj", "pair"}:
            raise EnvClusteringError(
                f"Invalid residualize_by={residualize_by!r}; expected one of none/attr/obj/pair"
            )
        if residualize_by_norm == "attr":
            group_ids = np.array([r.attr_id for r in rows], dtype=np.int64)
        elif residualize_by_norm == "obj":
            group_ids = np.array([r.obj_id for r in rows], dtype=np.int64)
        else:
            group_ids = np.array([r.pair_id for r in rows], dtype=np.int64)

        embeddings, resid_info = residualize_embeddings_by_group_mean(
            embeddings,
            group_ids,
            alpha=float(residualize_alpha),
        )
        preprocess = {
            "residualize_by": residualize_by_norm,
            "residualize": {
                "method": "group_mean",
                "alpha": float(residualize_alpha),
                **resid_info,
            },
        }

    pca_dims_list = _as_list(pca_dims)
    ks_list = _as_list(ks)
    if not pca_dims_list:
        raise EnvClusteringError("pca_dims must be non-empty")
    if not ks_list:
        raise EnvClusteringError("ks must be non-empty")

    results: Dict[Tuple[int, int], Dict[str, Path]] = {}
    for pca_dim in pca_dims_list:
        for k in ks_list:
            env_labels, info, pca_model, kmeans_model = cluster_env(embeddings, pca_dim=pca_dim, k=k, seed=seed)
            print(f"[cluster_env] pca_dim={pca_dim} variance_explained_sum={info.pca_variance_explained_ratio_sum:.6f}")
            print(f"[cluster_env] k={k} inertia={info.kmeans_inertia:.6f}")

            tag = f"seed{int(seed)}_pca{int(pca_dim)}_k{int(k)}"
            if preprocess.get("residualize_by"):
                tag += f"_resid{preprocess['residualize_by']}"
                a = float(((preprocess.get('residualize') or {}).get('alpha')) or 0.0)
                if a > 0:
                    tag += f"_a{_format_float_for_tag(a)}"
            results[(int(pca_dim), int(k))] = write_env_artifacts(
                out_dir,
                sample_ids=sample_ids,
                env_labels=env_labels,
                run_info=info,
                feature_cache_dir=feature_cache_dir,
                feature_cache_metadata=feature_meta,
                index_csv_used=index_path,
                index_sha256_used=expected_sha or actual_sha,
                pca_model=pca_model,
                kmeans_model=kmeans_model,
                tag=tag,
                preprocess=preprocess,
            )
            print(f"[cluster_env] wrote env artifacts: {out_dir} ({tag})")
    return results
