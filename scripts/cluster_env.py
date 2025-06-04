from __future__ import annotations

import argparse
from pathlib import Path

from CausalCZSL.env.cluster import EnvClusteringError, cluster_env_from_feature_cache


def _parse_args() -> argparse.Namespace:
    default_features = Path(__file__).resolve().parents[1] / "data" / "mit_states" / "cache"
    default_out = Path(__file__).resolve().parents[1] / "data" / "mit_states" / "processed_envs_residualized"
    default_index = Path(__file__).resolve().parents[1] / "data" / "mit_states" / "mit_states_index.csv"

    p = argparse.ArgumentParser(description="Cluster frozen features into environment IDs via PCA + k-means.")
    p.add_argument(
        "--features",
        type=Path,
        default=default_features,
        help="Feature cache directory containing embeddings.npy + metadata.json.",
    )
    p.add_argument(
        "--index",
        type=Path,
        default=default_index,
        help="Override the index CSV used to read sample_id ordering (must match cache index sha256).",
    )
    p.add_argument(
        "--pca_dim",
        dest="pca_dim",
        type=int,
        nargs="+",
        default=[32, 64, 128],
        help="PCA output dimension(s). Pass multiple values to run a sweep.",
    )
    p.add_argument(
        "--k",
        type=int,
        nargs="+",
        default=[5, 8, 10, 12, 16, 20, 26, 32],
        help="Number(s) of k-means clusters. Pass multiple values to run a sweep.",
    )
    p.add_argument("--seed", type=int, 
                   nargs="+",
                   default=[0, 42, 81, 1943], help="Random seed (k-means init).")
    p.add_argument(
        "--residualize-by",
        type=str,
        default="none",
        choices=["none", "attr", "obj", "pair"],
        help=(
            "Optional residualization before clustering: subtract per-(attr|obj|pair) mean embedding "
            "so env captures within-group variation rather than semantic identity."
        ),
    )
    p.add_argument(
        "--residualize-alpha",
        type=float,
        default=0.0,
        help=(
            "Shrinkage strength for residualization (alpha>=0). If >0, per-group mean is shrunk toward global mean; "
            "useful when some groups are small."
        ),
    )
    p.add_argument("--out", type=Path, default=default_out, help="Output directory for env artifacts.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    pca_dims = [int(v) for v in args.pca_dim]
    ks = [int(v) for v in args.k]
    seeds = [int(v) for v in args.seed]
    residulize_by = args.residualize_by
    residualize_alpha = float(args.residualize_alpha)

    seeds = [42]
    pca_dims = [32]
    ks = [10]
    residulize_by = "none"
    residualize_alpha = 0.0

    for seed in seeds:
        cluster_env_from_feature_cache(
            feature_cache_dir=args.features,
            out_dir=args.out,
            pca_dims=pca_dims,
            ks=ks,
            seed=seed,
            index_csv=args.index,
            residualize_by=residulize_by,
            residualize_alpha=residualize_alpha,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
