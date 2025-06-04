from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Optional

# Allow running this script directly (python scripts/env_diagnostics.py) without installing the package.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from CausalCZSL.env.diagnostics import EnvDiagnosticsError, ScreeningThreshold, run_env_diagnostics


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Env clustering diagnostics: grids + probes + screening.")
    p.add_argument(
        "--env-dir",
        type=Path,
        default=Path("data/mit_states/processed_envs_residualized"),
        help="Directory containing one or more env_ids CSVs (requires sample_id, env_cluster columns).",
    )
    p.add_argument(
        "--index",
        type=Path,
        default=Path("data/mit_states/mit_states_index.csv"),
        help="Path to dataset index CSV (e.g., mit_states_index.csv).",
    )
    p.add_argument(
        "--images-root",
        type=Path,
        default=None,
        help="Path to images root (contains subfolders referenced by index image_path). If omitted, inferred.",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "Output directory for diagnostics artifacts. "
            "If omitted, defaults to --env-dir and writes per-CSV subdirectories."
        ),
    )
    p.add_argument("--seed", type=int, default=0, help="Seed for probe train/test split.")
    p.add_argument(
        "--max-over-majority-delta",
        type=float,
        default=0.10,
        help="Flag if probe_acc > majority_acc + delta.",
    )
    p.add_argument(
        "--n-visualize-clusters",
        type=int,
        default=3,
        help="How many clusters to render as grids (must be >= 3 to satisfy T2.2 AC1).",
    )
    return p.parse_args()


def _iter_csvs(env_dir: Path) -> list[Path]:
    if not env_dir.exists():
        raise SystemExit(f"[env_diagnostics] --env-dir does not exist: {env_dir}")
    if not env_dir.is_dir():
        raise SystemExit(f"[env_diagnostics] --env-dir must be a directory: {env_dir}")

    def is_env_ids_csv(path: Path) -> bool:
        try:
            with path.open("r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    return False
                required = {"sample_id", "env_cluster"}
                return required.issubset(set(reader.fieldnames))
        except Exception:
            return False

    csvs: list[Path] = []

    # Allow env_ids CSVs to live either directly in env_dir or one level below.
    for p in env_dir.iterdir():
        if p.is_file() and p.suffix.lower() == ".csv" and is_env_ids_csv(p):
            csvs.append(p)
        elif p.is_dir():
            for file in p.iterdir():
                if file.is_file() and file.suffix.lower() == ".csv" and is_env_ids_csv(file):
                    csvs.append(file)

    # Keep deterministic order and avoid duplicates.
    return sorted(set(csvs))


def infer_tag_from_env_csv(env_csv: Path) -> Optional[str]:
    """
    Extract a run tag from an env_ids CSV filename.

    Convention: env_ids_<tag>.csv  -> tag
    Example: env_ids_seed0_pca32_k10.csv -> seed0_pca32_k10
    """
    stem = env_csv.stem
    prefix = "env_ids_"
    if stem.startswith(prefix) and len(stem) > len(prefix):
        return stem[len(prefix) :]
    return None


def main() -> int:
    args = _parse_args()

    threshold = ScreeningThreshold(max_over_majority_delta=float(args.max_over_majority_delta))

    failures = 0
    summary_rows: list[dict[str, object]] = []
    dep_summary_rows: list[dict[str, object]] = []
    csvs = _iter_csvs(args.env_dir)
    if not csvs:
        raise SystemExit(f"[env_diagnostics] no CSVs found in: {args.env_dir}")

    base_out = args.out or args.env_dir
    base_out.mkdir(parents=True, exist_ok=True)
    for env_csv in csvs:
        tag = infer_tag_from_env_csv(env_csv)
        out_dir = base_out / f"{tag or env_csv.stem}"
        report = run_env_diagnostics(
            env_csv=env_csv,
            index_csv=args.index,
            images_root=args.images_root,
            out_dir=out_dir,
            seed=args.seed,
            n_visualize_clusters=args.n_visualize_clusters,
            threshold=threshold,
            tag=tag,
        )

        print(f"[env_diagnostics] wrote: {out_dir} (from {env_csv.name})")
        print(
            "[env_diagnostics] probe(obj|c) "
            f"acc={report.probe_obj.accuracy:.4f} majority={report.probe_obj.majority_accuracy:.4f}"
        )
        print(
            "[env_diagnostics] probe(attr|c) "
            f"acc={report.probe_attr.accuracy:.4f} majority={report.probe_attr.majority_accuracy:.4f}"
        )
        print(f"[env_diagnostics] flagged={int(report.flagged)} delta={report.threshold.max_over_majority_delta:.4f}")

        for target, pr in [("obj", report.probe_obj), ("attr", report.probe_attr)]:
            cm = report.cluster_metrics_obj if target == "obj" else report.cluster_metrics_attr
            summary_rows.append(
                {
                    "env_csv": env_csv.name,
                    "tag": tag or "",
                    "out_dir": str(out_dir),
                    "status": "ok",
                    "error": "",
                    "target": target,
                    "accuracy": f"{pr.accuracy:.6f}",
                    "majority_accuracy": f"{pr.majority_accuracy:.6f}",
                    "n_classes": pr.n_classes,
                    "n_train": pr.n_train,
                    "n_test": pr.n_test,
                    "max_over_majority_delta": f"{report.threshold.max_over_majority_delta:.6f}",
                    "flagged": int(pr.accuracy > pr.majority_accuracy + float(report.threshold.max_over_majority_delta)),
                    "run_flagged": int(report.flagged),
                    "ami": f"{cm.ami:.6f}",
                    "nmi": f"{cm.nmi:.6f}",
                    "ari": f"{cm.ari:.6f}",
                    "purity": f"{cm.purity:.6f}",
                    "conditional_entropy_nats": f"{cm.conditional_entropy_nats:.6f}",
                    "conditional_entropy_normalized": f"{cm.conditional_entropy_normalized:.6f}",
                }
            )

        for x_name, dm in [
            ("attr", report.env_from_attr),
            ("obj", report.env_from_obj),
            ("pair", report.env_from_pair),
        ]:
            dep_summary_rows.append(
                {
                    "env_csv": env_csv.name,
                    "tag": tag or "",
                    "out_dir": str(out_dir),
                    "status": "ok",
                    "error": "",
                    "x": x_name,
                    "n": dm.n,
                    "n_x": dm.n_x,
                    "n_y": dm.n_y,
                    "h_y_nats": f"{dm.h_y_nats:.6f}",
                    "h_y_given_x_nats": f"{dm.h_y_given_x_nats:.6f}",
                    "mutual_info_nats": f"{dm.mutual_info_nats:.6f}",
                    "mi_fraction_of_hy": f"{dm.mi_fraction_of_hy:.6f}",
                    "hy_given_x_fraction_of_hy": f"{dm.hy_given_x_fraction_of_hy:.6f}",
                    "majority_accuracy": f"{dm.majority_accuracy:.6f}",
                    "run_flagged": int(report.flagged),
                }
            )

    summary_csv = base_out / "probe_results_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "env_csv",
                "tag",
                "out_dir",
                "status",
                "error",
                "target",
                "accuracy",
                "majority_accuracy",
                "n_classes",
                "n_train",
                "n_test",
                "max_over_majority_delta",
                "flagged",
                "run_flagged",
                "ami",
                "nmi",
                "ari",
                "purity",
                "conditional_entropy_nats",
                "conditional_entropy_normalized",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[env_diagnostics] wrote summary: {summary_csv}")

    dep_summary_csv = base_out / "env_dependency_metrics_summary.csv"
    with dep_summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "env_csv",
                "tag",
                "out_dir",
                "status",
                "error",
                "x",
                "n",
                "n_x",
                "n_y",
                "h_y_nats",
                "h_y_given_x_nats",
                "mutual_info_nats",
                "mi_fraction_of_hy",
                "hy_given_x_fraction_of_hy",
                "majority_accuracy",
                "run_flagged",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(dep_summary_rows)
    print(f"[env_diagnostics] wrote summary: {dep_summary_csv}")

    if failures:
        print(f"[env_diagnostics] done with {failures} failure(s)")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
