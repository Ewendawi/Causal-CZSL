from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib 


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Visualize env_diagnostics probe_results_summary.csv "
            "(and optionally env_dependency_metrics_summary.csv)."
        )
    )
    p.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("data/mit_states/processed_envs/probe_results_summary.csv"),
        help="Path to probe_results_summary.csv produced by scripts/env_diagnostics.py.",
    )
    p.add_argument(
        "--dep-summary-csv",
        type=Path,
        default=None,
        help=(
            "Optional path to env_dependency_metrics_summary.csv produced by scripts/env_diagnostics.py. "
            "If omitted, defaults to <summary-csv parent>/env_dependency_metrics_summary.csv when present."
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for plots. Defaults to <summary-csv parent>/diagnostics_plots.",
    )
    p.add_argument("--dpi", type=int, default=160, help="PNG DPI.")
    p.add_argument(
        "--write-aggregated-csv",
        action="store_true",
        help="Also write an aggregated per-run CSV (one row per tag).",
    )
    return p.parse_args()


_TAG_RE = re.compile(r"seed(?P<seed>\d+)_pca(?P<pca_dim>\d+)_k(?P<k>\d+)$")


def _require_columns(df: pd.DataFrame, required: Iterable[str], *, path: Path) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"[visualize_env_diagnostics] missing columns in {path}: {missing}")


def _read_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"[visualize_env_diagnostics] summary CSV does not exist: {path}")
    df = pd.read_csv(path)
    _require_columns(
        df,
        [
            "tag",
            "status",
            "target",
            "accuracy",
            "majority_accuracy",
            "run_flagged",
            "nmi",
            "conditional_entropy_normalized",
        ],
        path=path,
    )

    numeric_cols = [
        "accuracy",
        "majority_accuracy",
        "run_flagged",
        "flagged",
        "ami",
        "nmi",
        "ari",
        "purity",
        "conditional_entropy_nats",
        "conditional_entropy_normalized",
        "n_classes",
        "n_train",
        "n_test",
        "max_over_majority_delta",
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tag"] = df["tag"].astype(str)
    df["target"] = df["target"].astype(str)
    return df


def _read_dep_summary(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"[visualize_env_diagnostics] dep summary CSV does not exist: {path}")
    df = pd.read_csv(path)
    _require_columns(
        df,
        [
            "tag",
            "status",
            "x",
            "mi_fraction_of_hy",
            "hy_given_x_fraction_of_hy",
            "majority_accuracy",
            "run_flagged",
        ],
        path=path,
    )

    numeric_cols = [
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
    ]
    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["tag"] = df["tag"].astype(str)
    df["x"] = df["x"].astype(str)
    df["status"] = df["status"].astype(str)
    return df


def _parse_tag_columns(df: pd.DataFrame) -> pd.DataFrame:
    seed: list[int | None] = []
    pca_dim: list[int | None] = []
    k: list[int | None] = []

    for tag in df["tag"].tolist():
        m = _TAG_RE.fullmatch(str(tag))
        if m is None:
            seed.append(None)
            pca_dim.append(None)
            k.append(None)
        else:
            seed.append(int(m["seed"]))
            pca_dim.append(int(m["pca_dim"]))
            k.append(int(m["k"]))

    out = df.copy()
    out["seed"] = seed
    out["pca_dim"] = pca_dim
    out["k"] = k
    return out


def _aggregate_runs(summary: pd.DataFrame) -> pd.DataFrame:
    ok = summary[summary["status"].astype(str).eq("ok")].copy()
    ok = _parse_tag_columns(ok)

    required_targets = {"obj", "attr"}
    targets = set(ok["target"].unique().tolist())
    if not required_targets.issubset(targets):
        raise SystemExit(
            f"[visualize_env_diagnostics] expected targets {sorted(required_targets)}, got {sorted(targets)}"
        )

    value_cols = [
        "accuracy",
        "majority_accuracy",
        "flagged",
        "ami",
        "nmi",
        "ari",
        "purity",
        "conditional_entropy_nats",
        "conditional_entropy_normalized",
        "n_classes",
        "n_train",
        "n_test",
    ]

    idx = [c for c in ["tag", "seed", "pca_dim", "k", "env_csv", "out_dir", "status", "max_over_majority_delta"] if c in ok]
    if "run_flagged" in ok.columns:
        idx.append("run_flagged")

    pivot = ok.pivot_table(index=idx, columns="target", values=value_cols, aggfunc="first")
    pivot.columns = [f"{metric}_{target}" for (metric, target) in pivot.columns.to_list()]
    runs = pivot.reset_index()

    for tgt in ["obj", "attr"]:
        if f"accuracy_{tgt}" in runs.columns and f"majority_accuracy_{tgt}" in runs.columns:
            runs[f"delta_over_majority_{tgt}"] = runs[f"accuracy_{tgt}"] - runs[f"majority_accuracy_{tgt}"]
    if "run_flagged" in runs.columns:
        runs["run_flagged"] = runs["run_flagged"].fillna(0).astype(int)

    return runs


def _aggregate_dep_runs(dep_summary: pd.DataFrame) -> pd.DataFrame:
    ok = dep_summary[dep_summary["status"].astype(str).eq("ok")].copy()
    ok = _parse_tag_columns(ok)

    required_x = {"attr", "obj", "pair"}
    xs = set(ok["x"].unique().tolist())
    if not required_x.issubset(xs):
        raise SystemExit(f"[visualize_env_diagnostics] expected x {sorted(required_x)}, got {sorted(xs)}")

    value_cols = [
        "n",
        "n_x",
        "n_y",
        "h_y_nats",
        "h_y_given_x_nats",
        "mutual_info_nats",
        "mi_fraction_of_hy",
        "hy_given_x_fraction_of_hy",
        "majority_accuracy",
    ]

    idx = [c for c in ["tag", "seed", "pca_dim", "k", "env_csv", "out_dir", "status"] if c in ok]
    if "run_flagged" in ok.columns:
        idx.append("run_flagged")

    pivot = ok.pivot_table(index=idx, columns="x", values=value_cols, aggfunc="first")
    pivot.columns = [f"{metric}_{x}" for (metric, x) in pivot.columns.to_list()]
    runs = pivot.reset_index()

    if "run_flagged" in runs.columns:
        runs["run_flagged"] = runs["run_flagged"].fillna(0).astype(int)

    return runs


def _plot_dep_trend_by_k(
    dep_runs: pd.DataFrame,
    *,
    out_dir: Path,
    dpi: int,
    metric: str,
    ylabel: str,
    title: str,
    out_name: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    by_k = (
        dep_runs.groupby("k", as_index=False)
        .agg(
            attr_mean=(f"{metric}_attr", "mean"),
            attr_min=(f"{metric}_attr", "min"),
            attr_max=(f"{metric}_attr", "max"),
            obj_mean=(f"{metric}_obj", "mean"),
            obj_min=(f"{metric}_obj", "min"),
            obj_max=(f"{metric}_obj", "max"),
            pair_mean=(f"{metric}_pair", "mean"),
            pair_min=(f"{metric}_pair", "min"),
            pair_max=(f"{metric}_pair", "max"),
            n=("tag", "size"),
            flagged=("run_flagged", "sum") if "run_flagged" in dep_runs.columns else ("tag", "size"),
        )
        .sort_values("k")
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = by_k["k"].to_numpy()

    ax.plot(x, by_k["attr_mean"].to_numpy(), label=f"attr {metric}", linewidth=2)
    ax.fill_between(x, by_k["attr_min"].to_numpy(), by_k["attr_max"].to_numpy(), alpha=0.15)
    ax.plot(x, by_k["obj_mean"].to_numpy(), label=f"obj {metric}", linewidth=2)
    ax.fill_between(x, by_k["obj_min"].to_numpy(), by_k["obj_max"].to_numpy(), alpha=0.15)
    ax.plot(x, by_k["pair_mean"].to_numpy(), label=f"pair {metric}", linewidth=2)
    ax.fill_between(x, by_k["pair_min"].to_numpy(), by_k["pair_max"].to_numpy(), alpha=0.15)

    ax.set_xlabel("k (#clusters)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    if y_min is not None or y_max is not None:
        ax.set_ylim(bottom=y_min, top=y_max)

    out_path = out_dir / out_name
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _savefig(fig, path: Path, *, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi), bbox_inches="tight")


def _plot_trend_by_k(
    runs: pd.DataFrame,
    *,
    out_dir: Path,
    dpi: int,
    metric: str,
    ylabel: str,
    title: str,
    y_min: float | None = None,
    y_max: float | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    by_k = (
        runs.groupby("k", as_index=False)
        .agg(
            obj_mean=(f"{metric}_obj", "mean"),
            obj_min=(f"{metric}_obj", "min"),
            obj_max=(f"{metric}_obj", "max"),
            attr_mean=(f"{metric}_attr", "mean"),
            attr_min=(f"{metric}_attr", "min"),
            attr_max=(f"{metric}_attr", "max"),
            n=("tag", "size"),
            flagged=("run_flagged", "sum") if "run_flagged" in runs.columns else ("tag", "size"),
        )
        .sort_values("k")
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = by_k["k"].to_numpy()
    ax.plot(x, by_k["obj_mean"].to_numpy(), label=f"obj {metric}", linewidth=2)
    ax.fill_between(x, by_k["obj_min"].to_numpy(), by_k["obj_max"].to_numpy(), alpha=0.15)
    ax.plot(x, by_k["attr_mean"].to_numpy(), label=f"attr {metric}", linewidth=2)
    ax.fill_between(x, by_k["attr_min"].to_numpy(), by_k["attr_max"].to_numpy(), alpha=0.15)
    ax.set_xlabel("k (#clusters)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    if y_min is not None or y_max is not None:
        ax.set_ylim(bottom=y_min, top=y_max)

    out_path = out_dir / f"trend_k_{metric}.png"
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_flagged_by_k(runs: pd.DataFrame, *, out_dir: Path, dpi: int) -> Path:
    import matplotlib.pyplot as plt

    if "run_flagged" not in runs.columns:
        raise SystemExit("[visualize_env_diagnostics] run_flagged column missing; cannot plot flagged_by_k")

    by_k = (
        runs.groupby("k", as_index=False)
        .agg(n=("tag", "size"), flagged=("run_flagged", "sum"))
        .sort_values("k")
    )
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = by_k["k"].to_numpy()
    ax.bar(x, by_k["flagged"].to_numpy(), width=0.8, label="flagged runs")
    ax.plot(x, by_k["n"].to_numpy(), color="black", linewidth=1.5, label="total runs")
    ax.set_xlabel("k (#clusters)")
    ax.set_ylabel("count")
    ax.set_title("Flagged runs by k")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()

    out_path = out_dir / "flagged_by_k.png"
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_heatmap(runs: pd.DataFrame, *, out_dir: Path, dpi: int, metric: str, title: str) -> Path:
    import matplotlib.pyplot as plt

    table = runs.pivot_table(index="pca_dim", columns="k", values=metric, aggfunc="mean")
    table = table.sort_index().sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    data = table.to_numpy()
    im = ax.imshow(data, aspect="auto", interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("k (#clusters)")
    ax.set_ylabel("pca_dim")
    ax.set_xticks(np.arange(table.shape[1]))
    ax.set_xticklabels([str(int(v)) for v in table.columns.tolist()])
    ax.set_yticks(np.arange(table.shape[0]))
    ax.set_yticklabels([str(int(v)) for v in table.index.tolist()])
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    out_path = out_dir / f"heatmap_{metric}.png"
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_scatter_k(runs: pd.DataFrame, *, out_dir: Path, dpi: int) -> Path:
    import matplotlib.pyplot as plt

    x = runs["accuracy_obj"].to_numpy()
    y = runs["accuracy_attr"].to_numpy()
    k = runs["k"].to_numpy()

    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    sc = ax.scatter(x, y, c=k, cmap="viridis", s=50, alpha=0.85)
    if "run_flagged" in runs.columns:
        flagged = runs["run_flagged"].to_numpy().astype(int) == 1
        if np.any(flagged):
            ax.scatter(
                x[flagged],
                y[flagged],
                facecolors="none",
                edgecolors="red",
                linewidths=2.0,
                s=90,
                label="flagged",
            )
            ax.legend()

    ax.set_xlabel("probe accuracy (obj | cluster)")
    ax.set_ylabel("probe accuracy (attr | cluster)")
    ax.set_title("Probe accuracy scatter (colored by k)")
    ax.grid(True, alpha=0.25)
    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="k")

    out_path = out_dir / "scatter_obj_vs_attr_accuracy.png"
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def _plot_scatter_two_targets(
    runs: pd.DataFrame,
    *,
    out_dir: Path,
    x_metric: str,
    y_metric: str,
    xlabel: str,
    ylabel: str,
    title: str,
    out_name: str,
    dpi: int,
    color_by: str = "k",
    add_identity_line: bool = False,
) -> Path:
    import matplotlib.pyplot as plt

    x_obj = runs[f"{x_metric}_obj"].to_numpy()
    y_obj = runs[f"{y_metric}_obj"].to_numpy()
    x_attr = runs[f"{x_metric}_attr"].to_numpy()
    y_attr = runs[f"{y_metric}_attr"].to_numpy()

    if color_by in runs.columns:
        c = runs[color_by].to_numpy()
        cmin = float(np.nanmin(c))
        cmax = float(np.nanmax(c))
        norm = plt.Normalize(vmin=cmin, vmax=cmax)
    else:
        c = None
        norm = None

    def _finite_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.isfinite(a) & np.isfinite(b)

    m_obj = _finite_mask(x_obj, y_obj)
    m_attr = _finite_mask(x_attr, y_attr)

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    sc = None

    if c is None:
        ax.scatter(x_obj[m_obj], y_obj[m_obj], marker="o", s=48, alpha=0.8, label="obj")
        ax.scatter(x_attr[m_attr], y_attr[m_attr], marker="^", s=48, alpha=0.8, label="attr")
    else:
        sc = ax.scatter(
            x_obj[m_obj],
            y_obj[m_obj],
            c=c[m_obj],
            cmap="viridis",
            norm=norm,
            marker="o",
            s=52,
            alpha=0.85,
            label="obj",
        )
        ax.scatter(
            x_attr[m_attr],
            y_attr[m_attr],
            c=c[m_attr],
            cmap="viridis",
            norm=norm,
            marker="^",
            s=52,
            alpha=0.85,
            label="attr",
        )

    if "run_flagged" in runs.columns:
        flagged = runs["run_flagged"].to_numpy().astype(int) == 1
        mf_obj = m_obj & flagged
        mf_attr = m_attr & flagged
        if np.any(mf_obj):
            ax.scatter(
                x_obj[mf_obj],
                y_obj[mf_obj],
                facecolors="none",
                edgecolors="red",
                linewidths=2.0,
                marker="o",
                s=95,
            )
        if np.any(mf_attr):
            ax.scatter(
                x_attr[mf_attr],
                y_attr[mf_attr],
                facecolors="none",
                edgecolors="red",
                linewidths=2.0,
                marker="^",
                s=95,
            )

    if add_identity_line:
        xs = np.concatenate([x_obj[m_obj], x_attr[m_attr]], axis=0)
        ys = np.concatenate([y_obj[m_obj], y_attr[m_attr]], axis=0)
        if xs.size and ys.size:
            lo = float(np.nanmin(np.concatenate([xs, ys])))
            hi = float(np.nanmax(np.concatenate([xs, ys])))
            ax.plot([lo, hi], [lo, hi], linestyle="--", color="gray", linewidth=1.2, alpha=0.7)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()

    if sc is not None:
        fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label=color_by)

    out_path = out_dir / out_name
    _savefig(fig, out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def main() -> int:
    args = _parse_args()
    out_dir = args.out_dir or (args.summary_csv.parent / "diagnostics_plots")

    summary = _read_summary(args.summary_csv)
    runs = _aggregate_runs(summary)

    out_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    if args.write_aggregated_csv:
        agg_path = out_dir / "probe_results_runs.csv"
        runs.to_csv(agg_path, index=False)
        written.append(agg_path)

    # Core plots
    written.append(
        _plot_trend_by_k(
            runs,
            out_dir=out_dir,
            dpi=args.dpi,
            metric="accuracy",
            ylabel="accuracy",
            title="Probe accuracy vs k (mean ± min/max across seeds/pca)",
            # y_min=0.0,
            # y_max=1.0,
        )
    )
    written.append(
        _plot_trend_by_k(
            runs,
            out_dir=out_dir,
            dpi=args.dpi,
            metric="nmi",
            ylabel="NMI",
            title="NMI(cluster, label) vs k (mean ± min/max across seeds/pca)",
            # y_min=0.0,
            # y_max=1.0,
        )
    )
    written.append(
        _plot_trend_by_k(
            runs,
            out_dir=out_dir,
            dpi=args.dpi,
            metric="conditional_entropy_normalized",
            ylabel="H(Y|C) / log(|Y|)",
            title="Conditional entropy normalized vs k (mean ± min/max across seeds/pca)",
            # y_min=0.0,
            # y_max=1.0,
        )
    )
    if "run_flagged" in runs.columns:
        written.append(_plot_flagged_by_k(runs, out_dir=out_dir, dpi=args.dpi))

    # Hyperparam heatmaps (mean across seeds)
    if {"pca_dim", "k"}.issubset(set(runs.columns)):
        written.append(
            _plot_heatmap(
                runs,
                out_dir=out_dir,
                dpi=args.dpi,
                metric="accuracy_obj",
                title="Mean obj probe accuracy by (pca_dim, k)",
            )
        )
        written.append(
            _plot_heatmap(
                runs,
                out_dir=out_dir,
                dpi=args.dpi,
                metric="nmi_obj",
                title="Mean obj NMI(cluster, obj) by (pca_dim, k)",
            )
        )

    written.append(_plot_scatter_k(runs, out_dir=out_dir, dpi=args.dpi))
    written.append(
        _plot_scatter_two_targets(
            runs,
            out_dir=out_dir,
            dpi=args.dpi,
            x_metric="purity",
            y_metric="accuracy",
            xlabel="purity",
            ylabel="probe accuracy",
            title="Purity vs probe accuracy (obj/attr, colored by k)",
            out_name="scatter_purity_vs_accuracy.png",
            color_by="k",
            add_identity_line=True,
        )
    )

    # Optional dependency-metrics plots
    dep_path = args.dep_summary_csv
    if dep_path is None:
        candidate = args.summary_csv.parent / "env_dependency_metrics_summary.csv"
        dep_path = candidate if candidate.exists() else None

    if dep_path is not None:
        dep_summary = _read_dep_summary(dep_path)
        dep_runs = _aggregate_dep_runs(dep_summary)
        if args.write_aggregated_csv:
            dep_agg_path = out_dir / "env_dependency_metrics_runs.csv"
            dep_runs.to_csv(dep_agg_path, index=False)
            written.append(dep_agg_path)

        written.append(
            _plot_dep_trend_by_k(
                dep_runs,
                out_dir=out_dir,
                dpi=args.dpi,
                metric="mi_fraction_of_hy",
                ylabel="I(Y;X) / H(Y)",
                title="Env predictability: MI fraction vs k (mean ± min/max)",
                out_name="dep_trend_k_mi_fraction_of_hy.png",
                y_min=0.0,
                y_max=1.0,
            )
        )
        written.append(
            _plot_dep_trend_by_k(
                dep_runs,
                out_dir=out_dir,
                dpi=args.dpi,
                metric="majority_accuracy",
                ylabel="majority_accuracy",
                title="Env predictability: majority accuracy vs k (mean ± min/max)",
                out_name="dep_trend_k_majority_accuracy.png",
                y_min=0.0,
                y_max=1.0,
            )
        )
    written.append(
        _plot_scatter_two_targets(
            runs,
            out_dir=out_dir,
            dpi=args.dpi,
            x_metric="ami",
            y_metric="ari",
            xlabel="AMI(cluster, label)",
            ylabel="ARI(cluster, label)",
            title="AMI vs ARI (obj/attr, colored by k)",
            out_name="scatter_ami_vs_ari.png",
            color_by="k",
        )
    )

    print(f"[visualize_env_diagnostics] runs: {len(runs)} (from {args.summary_csv})")
    for p in written:
        print(f"[visualize_env_diagnostics] wrote: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
