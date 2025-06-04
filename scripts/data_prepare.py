from __future__ import annotations

import argparse
from pathlib import Path

from CausalCZSL.features.index import MitStatesDataError, build_mit_states_index, file_sha256


def _parse_args() -> argparse.Namespace:
    default_mit_states_root = Path(__file__).resolve().parents[1] / "data" / "mit_states"

    p = argparse.ArgumentParser(description="Prepare dataset indices (no data redistribution).")
    p.add_argument("--dataset", default="mit_states", choices=["mit_states"], help="Dataset name.")
    p.add_argument("--root", default=default_mit_states_root, type=Path, help="Dataset root directory.")
    default_out = default_mit_states_root
    p.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help="Output directory for index artifacts (default: repo's data/mit_states/ next to index.py).",
    )
    p.add_argument("--seed", type=int, default=0, help="Seed (kept for CLI stability; unused in indexing).")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of samples (deterministic: first N after sorting).",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    # Test
    # args.limit = 20

    if args.dataset != "mit_states":
        raise SystemExit(f"Unsupported dataset: {args.dataset}")

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "mit_states_index.csv"

    try:
        build_mit_states_index(args.root, out_csv, seed=args.seed, limit=args.limit)
    except MitStatesDataError as e:
        raise SystemExit(f"[data_prepare] error: {e}") from e

    sha = file_sha256(out_csv)
    (out_dir / "mit_states_index.sha256").write_text(f"{sha}  {out_csv.name}\n", encoding="utf-8")
    print(f"[data_prepare] wrote: {out_csv}")
    print(f"[data_prepare] sha256: {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
