from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class RunResult:
    setting: str
    run: str
    run_dir: Path
    metrics: Dict[str, Optional[float]]
    metrics_path: Path
    config: Dict[str, Any]
    history: Optional[List[Dict[str, Any]]] = None


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_resolved_config(path: Path) -> Dict[str, Any]:
    raw = _read_json(path)
    resolved = raw.get("_resolved")
    return resolved if isinstance(resolved, dict) else raw


def _get_dotted(d: Any, dotted: str) -> Any:
    cur: Any = d
    for key in dotted.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _coerce_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return float(x)
    try:
        return float(str(x))
    except Exception:  # noqa: BLE001
        return None


def _coerce_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return x
    if isinstance(x, float) and float(int(x)) == x:
        return int(x)
    try:
        return int(str(x))
    except Exception:  # noqa: BLE001
        return None


def _iter_run_dirs(sweep_dir: Path) -> Iterable[Tuple[str, Path]]:
    for setting_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir()):
        for run_dir in sorted(p for p in setting_dir.iterdir() if p.is_dir()):
            yield setting_dir.name, run_dir


def load_sweep(
    sweep_dir: Path,
    *,
    metric_keys: Sequence[str],
    history_metric_keys: Sequence[str] = (),
    metrics_filename: str = "metrics.json",
    config_filename: str = "config_resolved.json",
) -> List[RunResult]:
    rows: List[RunResult] = []
    metric_keys = [k.strip() for k in metric_keys if str(k).strip()]
    if not metric_keys:
        raise ValueError("metric_keys must be non-empty")
    history_metric_keys = [k.strip() for k in history_metric_keys if str(k).strip()]
    for setting, run_dir in _iter_run_dirs(sweep_dir):

        # filter
        if "no_plot" in setting:
            continue

        metrics_path = run_dir / metrics_filename
        config_path = run_dir / config_filename
        if not metrics_path.exists():
            continue
        metrics_raw = _read_json(metrics_path)
        metrics: Dict[str, Optional[float]] = {}
        for metric_key in metric_keys:
            metrics[metric_key] = _coerce_float(_get_dotted(metrics_raw, metric_key))
        history: Optional[List[Dict[str, Any]]] = None
        if history_metric_keys:
            history = _extract_history(metrics_raw, history_metric_keys=history_metric_keys)
        config = _read_resolved_config(config_path) if config_path.exists() else {}
        rows.append(
            RunResult(
                setting=setting,
                run=run_dir.name,
                run_dir=run_dir,
                metrics=metrics,
                metrics_path=metrics_path,
                config=config,
                history=history,
            )
        )
    return rows


def _format_float(x: Optional[float]) -> str:
    return "NA" if x is None else f"{x:.4f}"


def _summarize_setting(values: Sequence[Optional[float]]) -> Tuple[Optional[float], Optional[float], int]:
    xs = [v for v in values if v is not None]
    if not xs:
        return None, None, 0
    if len(xs) == 1:
        return xs[0], 0.0, 1
    return mean(xs), pstdev(xs), len(xs)


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(header))
        w.writeheader()
        w.writerows(rows)


def _split_csv_list(s: str) -> List[str]:
    return [p.strip() for p in str(s).split(",") if p.strip()]


def _metric_to_col(metric_key: str, suffix: str) -> str:
    safe = metric_key.strip().replace(".", "_")
    return f"{safe}_{suffix}"


def _extract_history(metrics_raw: Dict[str, Any], *, history_metric_keys: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
    history_obj = _get_dotted(metrics_raw, "metrics.history")
    if not isinstance(history_obj, list) or not history_obj:
        return None
    filtered: List[Dict[str, Any]] = []
    for entry in history_obj:
        if not isinstance(entry, dict):
            continue
        epoch = _coerce_int(entry.get("epoch"))
        row: Dict[str, Any] = {"epoch": epoch}
        for k in history_metric_keys:
            row[k] = _coerce_float(entry.get(k))
        filtered.append(row)
    return filtered or None


def _aggregate_history_per_setting(
    rows: Sequence[RunResult],
    *,
    history_metric_keys: Sequence[str],
) -> List[Dict[str, Any]]:
    history_metric_keys = [k.strip() for k in history_metric_keys if str(k).strip()]
    by_setting: Dict[str, List[RunResult]] = {}
    for r in rows:
        by_setting.setdefault(r.setting, []).append(r)

    per_setting: List[Dict[str, Any]] = []
    for setting, runs in sorted(by_setting.items(), key=lambda kv: kv[0]):
        epochs_set: set[int] = set()
        run_epoch_maps: List[Dict[int, Dict[str, Optional[float]]]] = []
        for r in runs:
            if not r.history:
                continue
            epoch_map: Dict[int, Dict[str, Optional[float]]] = {}
            for entry in r.history:
                epoch = entry.get("epoch")
                if not isinstance(epoch, int):
                    continue
                epoch_map[epoch] = {k: _coerce_float(entry.get(k)) for k in history_metric_keys}
                epochs_set.add(epoch)
            run_epoch_maps.append(epoch_map)

        epochs = sorted(epochs_set)
        setting_row: Dict[str, Any] = {"setting": setting, "epochs": epochs}
        for k in history_metric_keys:
            mean_list: List[Optional[float]] = []
            std_list: List[Optional[float]] = []
            n_list: List[int] = []
            for epoch in epochs:
                vals: List[Optional[float]] = []
                for epoch_map in run_epoch_maps:
                    if epoch not in epoch_map:
                        continue
                    vals.append(epoch_map[epoch].get(k))
                m, s, n = _summarize_setting(vals)
                mean_list.append(m)
                std_list.append(s)
                n_list.append(n)
            setting_row[k] = {"mean": mean_list, "std": std_list, "n": n_list}
        setting_row["n_runs"] = len([r for r in runs if r.history])
        per_setting.append(setting_row)
    return per_setting




def _plot_history_summary(
    history_payload: Dict[str, Any],
    *,
    out_path: Path,
    settings: Optional[Sequence[str]] = None,
) -> None:
    metrics: List[str] = [str(m) for m in history_payload.get("history_metrics", []) if str(m).strip()]
    per_setting: List[Dict[str, Any]] = history_payload.get("per_setting", [])
    if not metrics or not isinstance(per_setting, list) or not per_setting:
        raise SystemExit("[compare_sweep] missing per_setting/history_metrics in history payload")

    settings_set = {s.strip() for s in (settings or []) if str(s).strip()}
    if settings_set:
        per_setting = [r for r in per_setting if str(r.get("setting", "")).strip() in settings_set]

    n_metrics = len(metrics)

    n_cols = n_metrics // 5 + 1
    n_rows = (n_metrics + n_cols - 1) // n_cols

    fig, axes = plt.subplots(
        nrows=n_rows,
        ncols=n_cols,
        figsize=(14, max(2.4 * n_rows, 3.0)),
        sharex=True,
        constrained_layout=True,
    )
    if n_metrics == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    legend_fontsize = 8
    if len(per_setting) >= 10:
        legend_fontsize = 6
    for ax, metric in zip(axes, metrics):
        for row in per_setting:
            setting = str(row.get("setting", "NA"))
            epochs = row.get("epochs", [])
            series = row.get(metric, {})
            if not isinstance(epochs, list) or not isinstance(series, dict):
                continue
            mean_vals = series.get("mean", [])
            std_vals = series.get("std", [])
            if not isinstance(mean_vals, list) or not mean_vals:
                continue

            xs: List[int] = []
            ys: List[float] = []
            ylo: List[float] = []
            yhi: List[float] = []
            for i in range(min(len(epochs), len(mean_vals))):
                m = mean_vals[i]
                if m is None:
                    continue
                epoch = epochs[i]
                if not isinstance(epoch, int):
                    continue
                xs.append(epoch)
                ys.append(float(m))
                if isinstance(std_vals, list) and i < len(std_vals) and std_vals[i] is not None:
                    s = float(std_vals[i])
                    ylo.append(float(m) - s)
                    yhi.append(float(m) + s)

            if not xs:
                continue
            ax.plot(xs, ys, linewidth=1.0, label=setting)
            if len(ylo) == len(xs) and len(yhi) == len(xs):
                ax.fill_between(xs, ylo, yhi, alpha=0.15)

        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=legend_fontsize, frameon=False, ncol=2)

    axes[-1].set_xlabel("epoch")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=260)
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    sweep_dir: Path = args.sweep_dir
    if not sweep_dir.exists():
        raise SystemExit(f"[compare_sweep] missing sweep dir: {sweep_dir}")

    metric_keys: List[str] = []
    if args.metrics:
        metric_keys.extend(_split_csv_list(args.metrics))
    if not metric_keys:
        metric_keys = [
            "metrics.eval.ood_test.top1",
            "metrics.eval.test.top1",
            "metrics.posthoc_env_probe.splits.test.acc",
            "metrics.posthoc_env_probe.splits.ood_test.acc",
            ]

    history_metric_keys = _split_csv_list(args.history_metrics)
    rows = load_sweep(sweep_dir, metric_keys=metric_keys, history_metric_keys=history_metric_keys)
    if not rows:
        raise SystemExit(f"[compare_sweep] no runs found under: {sweep_dir}")

    cfg_keys = [k.strip() for k in str(args.print_config_keys).split(",") if k.strip()]

    # Per-run table (sorted)
    primary_metric = metric_keys[0]
    rows_sorted = sorted(
        rows,
        # key=lambda r: (
        #     r.metrics.get(primary_metric) is None,
        #     -(r.metrics.get(primary_metric) or 0.0),
        #     r.setting,
        #     r.run,
        # ),
        key=lambda r: (
            r.setting,
            # r.run,
        ),
    )
    # rows_sorted = rows
    print(f"sweep_dir: {sweep_dir}")
    print(f"metrics:   {', '.join(metric_keys)}")
    print("")
    print("Per-run:")
    header = ["setting", "run"] + metric_keys + cfg_keys
    print("\t".join(header))
    for r in rows_sorted:
        fields: List[str] = [r.setting, r.run]
        for metric_key in metric_keys:
            fields.append(_format_float(r.metrics.get(metric_key)))
        for k in cfg_keys:
            v = r.config.get(k)
            fields.append("NA" if v is None else str(v))
        print("\t".join(fields))

    # Per-setting aggregate (mean/std)
    by_setting: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for r in rows_sorted:
        setting_bucket = by_setting.setdefault(r.setting, {k: [] for k in metric_keys})
        for metric_key in metric_keys:
            setting_bucket.setdefault(metric_key, []).append(r.metrics.get(metric_key))

    summary_rows: List[Dict[str, Any]] = []
    for setting, metric_map in by_setting.items():
        per_setting_row: Dict[str, Any] = {"setting": setting}
        ns: List[int] = []
        for metric_key in metric_keys:
            m, s, n = _summarize_setting(metric_map.get(metric_key, []))
            per_setting_row[f"{metric_key}_mean"] = m
            per_setting_row[f"{metric_key}_std"] = s
            ns.append(n)
        per_setting_row["n"] = max(ns) if ns else 0
        summary_rows.append(per_setting_row)

    summary_rows.sort(
        key=lambda d: (
            d["setting"],
            d.get(f"{primary_metric}_mean") is None,
            -(d.get(f"{primary_metric}_mean") or 0.0),
        )
    )

    print("")
    print("Per-setting (mean±std):")
    setting_header = ["setting"]
    for metric_key in metric_keys:
        setting_header.extend([f"{metric_key}_mean", f"{metric_key}_std"])
    setting_header.append("n")
    print("\t".join(setting_header))
    for _r in summary_rows:
        fields = [str(_r["setting"])]
        for metric_key in metric_keys:
            fields.append(_format_float(_r.get(f"{metric_key}_mean")))
            fields.append(_format_float(_r.get(f"{metric_key}_std")))
        fields.append(str(_r["n"]))
        print("\t".join(fields))

    out = args.out
    if out is None:
        out = sweep_dir / "summary.csv"

    out_path = Path(out)
    out_header = ["setting"]
    for metric_key in metric_keys:
        out_header.extend([_metric_to_col(metric_key, "mean"), _metric_to_col(metric_key, "std")])
    out_header.append("n")

    out_rows: List[Dict[str, Any]] = []
    for _r in summary_rows:
        row: Dict[str, Any] = {"setting": _r["setting"], "n": int(_r["n"])}
        for metric_key in metric_keys:
            mean_val = _r.get(f"{metric_key}_mean")
            std_val = _r.get(f"{metric_key}_std")
            row[_metric_to_col(metric_key, "mean")] = "" if mean_val is None else f"{float(mean_val):.6f}"
            row[_metric_to_col(metric_key, "std")] = "" if std_val is None else f"{float(std_val):.6f}"
        out_rows.append(row)
    _write_csv(out_path, out_header, out_rows)
    print(f"\nWrote: {out_path}")

    per_setting_history = _aggregate_history_per_setting(rows_sorted, history_metric_keys=history_metric_keys)
    history_out = sweep_dir / "history_summary.json"
    history_payload = {
        "sweep_dir": str(sweep_dir),
        "history_metrics": history_metric_keys,
        "per_setting": per_setting_history,
    }
    Path(history_out).parent.mkdir(parents=True, exist_ok=True)
    Path(history_out).write_text(json.dumps(history_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote: {history_out}")

    plot_out = sweep_dir / "history_summary.png"
    plot_settings = None
    _plot_history_summary(history_payload, out_path=Path(plot_out), settings=plot_settings)
    print(f"Wrote: {plot_out}")

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare metrics across a sweep directory produced in artifacts/runs/*.")
    p.add_argument("--sweep-dir", type=Path, default=Path("artifacts/runs/sweep_causal"))
    p.add_argument(
        "--metrics",
        type=str,
        default=None,
        help="Comma-separated metric keys (alternative to repeating --metric).",
    )
    p.add_argument("--out", type=Path, default=None, help="Optional CSV output path (aggregated per setting).")
    p.add_argument(
        "--history-metrics",
        type=str,
        default="env_adv_loss,inv_loss,train_loss,train_decouple_loss, train_sample_loss, env_adv_acc, ood_test_top1, val_top1, test_top1",
        help="Comma-separated history metric keys under metrics.history[*].",
    )
    p.add_argument(
        "--print-config-keys",
        type=str,
        default="lambda_inv,inv_method,decouple_lambda,gamma_adv_max,enable_env_probe",
        help="Comma-separated config keys to print (per run).",
    )
    return p.parse_args()

if __name__ == "__main__":
    args = _parse_args()

    sweep_dir = "artifacts/runs/sweep_causal"
    # sweep_dir = "artifacts/runs/sweep_baseline_nce"
    # sweep_dir = "artifacts/runs/sweep_baseline"
    sweep_dir = "artifacts/runs/debug_causal_full_sweep"

    args.sweep_dir = Path(sweep_dir)

    main(args)
