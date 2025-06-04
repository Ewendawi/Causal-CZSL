from __future__ import annotations

import argparse
from pathlib import Path

from CausalCZSL.features.cache import CacheSpec, validate_cache, write_cache
from CausalCZSL.features.clip_b16 import Backend, create_embedder, resolve_image_paths
from CausalCZSL.features.index import file_sha256, load_mit_states_index


def _parse_args() -> argparse.Namespace:
    default_mit_states_root = Path(__file__).resolve().parents[1] / "data" / "mit_states"

    p = argparse.ArgumentParser(description="Extract frozen CLIP features and cache them.")
    p.add_argument("--dataset", default="mit_states", choices=["mit_states"], help="Dataset name.")
    p.add_argument(
        "--raw-root",
        default=default_mit_states_root,
        type=Path,
        help="Dataset root directory (contains release_dataset/images/).",
    )
    p.add_argument(
        "--root",
        dest="raw_root",
        type=Path,
        default=None,
        help="Alias for --raw-root (backwards compatible).",
    )
    p.add_argument(
        "--cache",
        default=default_mit_states_root / "cache",
        type=Path,
        help="Cache directory to write embeddings.npy + metadata.json.",
    )
    p.add_argument(
        "--index",
        type=Path,
        default=default_mit_states_root / "mit_states_index.csv",
        help="Path to dataset index CSV (default: repo data/mit_states/mit_states_index.csv).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of samples (deterministic: first N in index order).",
    )
    p.add_argument("--seed", type=int, default=0, help="Seed (stored in metadata; backend may ignore).")
    p.add_argument("--batch-size", type=int, default=32, help="Batch size (backend dependent).")
    p.add_argument(
        "--backend",
        choices=["hash", "clip"],
        default="clip",
        help="Embedding backend. Default 'hash' keeps this repo runnable without torch; use 'clip' when available.",
    )
    p.add_argument(
        "--pretrained",
        default="openai",
        help="For --backend clip: which pretrained weights to load; use 'none' to avoid weight downloads.",
    )
    p.add_argument(
        "--device",
        default=None,
        help="For --backend clip: device string like 'cpu' or 'cuda' (default: auto).",
    )
    p.add_argument("--force", action="store_true", help="Ignore existing cache and recompute.")

    args = p.parse_args()
    if args.raw_root is None:
        args.raw_root = default_mit_states_root

    # test args
    # args.cache = default_mit_states_root / "test_cache"
    # args.limit = 32
    # args.backend = "clip"

    return args

def extract_features(
    dataset: str = "mit_states",
    raw_root: Path = Path.home() / "data" / "mit_states",
    index: Path = Path.home() / "data" / "mit_states" / "mit_states_index.csv",
    cache: Path = Path.home() / "data" / "mit_states" / "cache",
    limit: int | None = None,
    seed: int = 0,
    batch_size: int = 32,
    backend: Backend = "clip",
    pretrained: str = "openai",
    device: str | None = None,
    force: bool = False,
) -> int:
    if dataset != "mit_states":
        raise SystemExit(f"Unsupported dataset: {dataset}")

    if not index.exists():
        raise SystemExit(
            f"[extract_features] missing index CSV: {index}\n"
            f"Run: python -m scripts.data_prepare --dataset mit_states --raw-root {raw_root} --seed {seed}"
        )

    try:
        rows = load_mit_states_index(index)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"[extract_features] failed to load index: {e}") from e

    if limit is not None:
        if limit <= 0:
            raise SystemExit(f"[extract_features] --limit must be positive, got {limit}")
        rows = rows[: limit]

    root = raw_root.expanduser().resolve()
    images_root = root / "images"
    if not images_root.exists():
        alt = root / "release_dataset" / "images"
        if alt.exists():
            images_root = alt
        else:
            raise SystemExit(f"[extract_features] missing images under dataset root: tried {images_root} and {alt}")

    rel_paths = [r.image_path for r in rows]
    image_paths = resolve_image_paths(images_root, rel_paths)
    missing = [str(p) for p in image_paths if not p.exists()]
    if missing:
        preview = "\n".join(missing[:5])
        raise SystemExit(
            f"[extract_features] index references {len(missing)} missing image files under {images_root}.\n{preview}"
        )

    embedder = create_embedder(
        backend,
        device=device,
        pretrained=pretrained if backend == "clip" else None,
        seed=seed,
    )
    index_sha = file_sha256(index)
    spec = CacheSpec(
        dataset=dataset,
        index_sha256=index_sha,
        seed=seed,
        backbone_name=embedder.spec.backbone_name,
        backend=embedder.spec.backend,
        preprocess=embedder.spec.preprocess,
        embedding_dim=embedder.spec.embedding_dim,
        dtype=embedder.spec.dtype,
    )

    if not force:
        ok, reason = validate_cache(cache, spec, n_samples=len(image_paths))
        if ok:
            print("[extract_features] cache hit; reusing embeddings (0 forward passes)")
            return 0
        print(f"[extract_features] cache invalid (reason: {reason}); recomputing")

    embeddings, n_forward = embedder.embed_paths(image_paths, batch_size=batch_size)
    if embeddings.shape[0] != len(image_paths):
        raise SystemExit(
            f"[extract_features] internal error: expected {len(image_paths)} embeddings, got {embeddings.shape[0]}"
        )

    write_cache(
        cache,
        spec,
        embeddings=embeddings,
        index_csv=index,
        n_forward_passes=n_forward,
    )
    print(f"[extract_features] wrote cache: {cache}")
    print(f"[extract_features] forward passes: {n_forward}")
    print(f"[extract_features] n_samples: {len(image_paths)} dim: {embeddings.shape[1]}")
    return 0

def main() -> int:
    args = _parse_args()
    return extract_features(
        dataset=args.dataset,
        raw_root=args.raw_root,
        index=args.index,
        cache=args.cache,
        limit=args.limit,
        seed=args.seed,
        batch_size=args.batch_size,
        backend=args.backend,
        pretrained=args.pretrained,
        device=args.device,
        force=args.force,
    )

if __name__ == "__main__":
    raise SystemExit(main())
