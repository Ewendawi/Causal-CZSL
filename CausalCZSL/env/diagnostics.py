from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from CausalCZSL.features.index import load_mit_states_index


class EnvDiagnosticsError(RuntimeError):

    pass


@dataclass(frozen=True)
class ProbeResult:
    accuracy: float
    majority_accuracy: float
    n_classes: int
    n_train: int
    n_test: int


def read_env_ids(env_csv: Path) -> Dict[int, int]:
    try:
        with env_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise EnvDiagnosticsError(f"Empty CSV: {env_csv}")
            required = {"sample_id", "env_cluster"}
            missing = required - set(reader.fieldnames)
            if missing:
                raise EnvDiagnosticsError(f"env CSV missing columns {sorted(missing)}: {env_csv}")
            out: Dict[int, int] = {}
            for row in reader:
                out[int(row["sample_id"])] = int(row["env_cluster"])
            return out
    except FileNotFoundError as e:
        raise EnvDiagnosticsError(f"Missing env CSV: {env_csv}") from e


def _infer_images_root(index_csv: Path) -> Optional[Path]:
    candidates = [
        index_csv.parent / "images",
        index_csv.parent / "release_dataset" / "images",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _load_image(path: Path):
    try:
        from PIL import Image  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise EnvDiagnosticsError(f"Missing dependency: pillow ({e})") from e

    try:
        return Image.open(path).convert("RGB")
    except Exception as e:  # noqa: BLE001
        raise EnvDiagnosticsError(f"Failed to load image: {path} ({e})") from e


def _make_grid(image_paths: List[Path], *, grid_w: int, grid_h: int, tile: int) -> Any:
    try:
        from PIL import Image  # type: ignore
    except Exception as e:  # noqa: BLE001
        raise EnvDiagnosticsError(f"Missing dependency: pillow ({e})") from e

    canvas = Image.new("RGB", (grid_w * tile, grid_h * tile), (255, 255, 255))
    for idx in range(min(len(image_paths), grid_w * grid_h)):
        r = idx // grid_w
        c = idx % grid_w
        img = _load_image(image_paths[idx]).resize((tile, tile))
        canvas.paste(img, (c * tile, r * tile))
    return canvas


def write_cluster_grids(
    *,
    env_by_sample_id: Dict[int, int],
    index_csv: Path,
    images_root: Path,
    out_dir: Path,
    n_clusters: int = 3,
    grid_w: int = 4,
    grid_h: int = 4,
    tile: int = 224,
) -> List[Path]:
    rows = load_mit_states_index(index_csv)
    by_id = {r.sample_id: r for r in rows}

    clusters: Dict[int, List[int]] = {}
    for sid, cid in env_by_sample_id.items():
        clusters.setdefault(int(cid), []).append(int(sid))

    if len(clusters) < n_clusters:
        raise EnvDiagnosticsError(f"Need at least {n_clusters} clusters for visualization, got {len(clusters)}")

    ordered = sorted(clusters.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    chosen = [cid for cid, _ in ordered[:n_clusters]]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for cid in chosen:
        sids = sorted(clusters[cid])
        img_paths: List[Path] = []
        for sid in sids[: grid_w * grid_h]:
            if sid not in by_id:
                continue
            img_paths.append(images_root / by_id[sid].image_path)
        if not img_paths:
            raise EnvDiagnosticsError(f"Cluster {cid} has no resolvable image paths for grid")
        grid = _make_grid(img_paths, grid_w=grid_w, grid_h=grid_h, tile=tile)
        out_path = out_dir / f"cluster_{cid}.png"
        grid.save(out_path)
        written.append(out_path)
    return written


def _maybe_stratify(y: np.ndarray) -> Optional[np.ndarray]:
    values, counts = np.unique(y, return_counts=True)
    if len(values) < 2:
        return None
    if int(counts.min()) < 2:
        return None
    return y


def _probe_from_env_id(
    env_ids: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    test_size: float = 0.25,
) -> ProbeResult:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import OneHotEncoder
    except Exception as e:  # noqa: BLE001
        raise EnvDiagnosticsError(f"Missing dependency: scikit-learn ({e})") from e

    env_ids = env_ids.reshape(-1, 1).astype(np.int64, copy=False)
    labels = labels.astype(np.int64, copy=False)
    if env_ids.shape[0] != labels.shape[0]:
        raise EnvDiagnosticsError("env_ids and labels must have same length")

    stratify = _maybe_stratify(labels)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            env_ids,
            labels,
            test_size=float(test_size),
            random_state=int(seed),
            stratify=stratify,
        )
    except ValueError:
        x_train, x_test, y_train, y_test = train_test_split(
            env_ids,
            labels,
            test_size=float(test_size),
            random_state=int(seed),
            stratify=None,
        )

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    x_train_oh = enc.fit_transform(x_train)
    x_test_oh = enc.transform(x_test)

    clf = LogisticRegression(
        random_state=int(seed),
        max_iter=1000,
        solver="lbfgs",
        n_jobs=1,
    )
    clf.fit(x_train_oh, y_train)
    acc = float(clf.score(x_test_oh, y_test))

    # majority baseline: predict most common train label for all test samples.
    values, counts = np.unique(y_train, return_counts=True)
    majority_label = int(values[int(np.argmax(counts))])
    maj_acc = float(np.mean((y_test == majority_label).astype(np.float32)))

    return ProbeResult(
        accuracy=acc,
        majority_accuracy=maj_acc,
        n_classes=int(len(np.unique(labels))),
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
    )


@dataclass(frozen=True)
class ScreeningThreshold:
    max_over_majority_delta: float = 0.10


@dataclass(frozen=True)
class ClusterLabelMetrics:
    ami: float
    nmi: float
    ari: float
    purity: float
    conditional_entropy_nats: float
    conditional_entropy_normalized: float
    n_clusters: int
    n_classes: int


def _cluster_label_metrics(cluster_ids: np.ndarray, label_ids: np.ndarray) -> ClusterLabelMetrics:
    """
    Compute clustering-label agreement metrics between C (cluster_ids) and Y (label_ids).

    - AMI/NMI/ARI: sklearn metrics comparing partitions
    - purity: sum_c max_y count(c,y) / N
    - conditional entropy H(Y|C) in nats, plus normalized by log(|Y|)
    """
    try:
        from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, normalized_mutual_info_score
    except Exception as e:  # noqa: BLE001
        raise EnvDiagnosticsError(f"Missing dependency: scikit-learn ({e})") from e

    cluster_ids = np.asarray(cluster_ids, dtype=np.int64)
    label_ids = np.asarray(label_ids, dtype=np.int64)
    if cluster_ids.ndim != 1 or label_ids.ndim != 1 or cluster_ids.shape[0] != label_ids.shape[0]:
        raise EnvDiagnosticsError("cluster_ids and label_ids must be 1D arrays with same length")
    n = int(cluster_ids.shape[0])
    if n <= 0:
        raise EnvDiagnosticsError("Cannot compute metrics on empty inputs")

    ami = float(adjusted_mutual_info_score(label_ids, cluster_ids))
    nmi = float(normalized_mutual_info_score(label_ids, cluster_ids))
    ari = float(adjusted_rand_score(label_ids, cluster_ids))

    # Build contingency table counts[C, Y] using compact indices.
    _, c_inv = np.unique(cluster_ids, return_inverse=True)
    _, y_inv = np.unique(label_ids, return_inverse=True)
    n_clusters = int(c_inv.max()) + 1
    n_classes = int(y_inv.max()) + 1
    counts = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(counts, (c_inv, y_inv), 1)

    cluster_sizes = counts.sum(axis=1).astype(np.float64)
    purity = float(counts.max(axis=1).sum() / float(n))

    # Conditional entropy H(Y|C) = sum_c p(c) * H(Y|c)
    ent = 0.0
    for c in range(n_clusters):
        size = float(cluster_sizes[c])
        if size <= 0:
            continue
        p = counts[c].astype(np.float64) / size
        # entropy in nats
        h = -float(np.sum(p[p > 0] * np.log(p[p > 0])))
        ent += (size / float(n)) * h

    denom = math.log(float(n_classes)) if n_classes > 1 else 1.0
    ent_norm = float(ent / denom) if denom > 0 else 0.0

    return ClusterLabelMetrics(
        ami=ami,
        nmi=nmi,
        ari=ari,
        purity=purity,
        conditional_entropy_nats=float(ent),
        conditional_entropy_normalized=float(ent_norm),
        n_clusters=int(n_clusters),
        n_classes=int(n_classes),
    )


@dataclass(frozen=True)
class DependencyMetrics:
    """Information-theoretic dependency proxies for predicting Y from X.

    Notes:
    - H(Y), H(Y|X), I(Y;X) are computed from empirical counts.
    - majority_accuracy is the expected accuracy of the deterministic rule y_hat(x)=argmax_y p(y|x).
    """

    n: int
    n_x: int
    n_y: int
    h_y_nats: float
    h_y_given_x_nats: float
    mutual_info_nats: float
    mi_fraction_of_hy: float
    hy_given_x_fraction_of_hy: float
    majority_accuracy: float


def _entropy_from_counts(counts: np.ndarray) -> float:
    counts = np.asarray(counts, dtype=np.float64)
    total = float(np.sum(counts))
    if total <= 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def dependency_metrics(*, x_ids: np.ndarray, y_ids: np.ndarray) -> DependencyMetrics:
    """Compute H(Y), H(Y|X), I(Y;X), and a majority-class baseline for Y from X."""

    x_ids = np.asarray(x_ids, dtype=np.int64)
    y_ids = np.asarray(y_ids, dtype=np.int64)
    if x_ids.ndim != 1 or y_ids.ndim != 1 or x_ids.shape[0] != y_ids.shape[0]:
        raise EnvDiagnosticsError("x_ids and y_ids must be 1D arrays with same length")
    n = int(x_ids.shape[0])
    if n <= 0:
        raise EnvDiagnosticsError("Cannot compute dependency metrics on empty inputs")

    # Compactify to [0..n_x), [0..n_y)
    _, x_inv = np.unique(x_ids, return_inverse=True)
    _, y_inv = np.unique(y_ids, return_inverse=True)
    n_x = int(x_inv.max()) + 1
    n_y = int(y_inv.max()) + 1

    counts = np.zeros((n_x, n_y), dtype=np.int64)
    np.add.at(counts, (x_inv, y_inv), 1)

    y_counts = counts.sum(axis=0)
    x_counts = counts.sum(axis=1)

    h_y = _entropy_from_counts(y_counts)

    # H(Y|X) = sum_x p(x) H(Y|x)
    hy_given_x = 0.0
    for xi in range(n_x):
        row = counts[xi]
        row_total = float(x_counts[xi])
        if row_total <= 0:
            continue
        p = row.astype(np.float64) / row_total
        p = p[p > 0]
        hy_given_x += (row_total / float(n)) * float(-np.sum(p * np.log(p)))

    mi = float(h_y - hy_given_x)
    if mi < 0 and mi > -1e-12:
        mi = 0.0

    mi_frac = float(mi / h_y) if h_y > 0 else 0.0
    hy_given_x_frac = float(hy_given_x / h_y) if h_y > 0 else 0.0
    majority_acc = float(np.sum(np.max(counts, axis=1)) / float(n))

    return DependencyMetrics(
        n=n,
        n_x=n_x,
        n_y=n_y,
        h_y_nats=float(h_y),
        h_y_given_x_nats=float(hy_given_x),
        mutual_info_nats=float(mi),
        mi_fraction_of_hy=float(mi_frac),
        hy_given_x_fraction_of_hy=float(hy_given_x_frac),
        majority_accuracy=float(majority_acc),
    )


@dataclass(frozen=True)
class EnvDiagnosticsReport:
    probe_obj: ProbeResult
    probe_attr: ProbeResult
    cluster_metrics_obj: ClusterLabelMetrics
    cluster_metrics_attr: ClusterLabelMetrics
    env_from_attr: DependencyMetrics
    env_from_obj: DependencyMetrics
    env_from_pair: DependencyMetrics
    threshold: ScreeningThreshold
    flagged: bool
    flag_reasons: List[str]


def run_env_diagnostics(
    *,
    env_csv: Path,
    index_csv: Path,
    out_dir: Path,
    images_root: Optional[Path] = None,
    seed: int = 0,
    n_visualize_clusters: int = 3,
    threshold: ScreeningThreshold = ScreeningThreshold(),
    tag: Optional[str] = None,
) -> EnvDiagnosticsReport:
    effective_tag = (tag or "").strip()
    suffix = f"_{effective_tag}" if effective_tag else ""

    env_by_sid = read_env_ids(env_csv)
    rows = load_mit_states_index(index_csv)
    if not rows:
        raise EnvDiagnosticsError(f"Index has no rows: {index_csv}")

    images_root_resolved = images_root or _infer_images_root(index_csv)
    if images_root_resolved is None:
        raise EnvDiagnosticsError("Could not infer images_root; pass --images-root explicitly.")
    images_root_resolved = images_root_resolved
    if not images_root_resolved.exists():
        raise EnvDiagnosticsError(f"images_root does not exist: {images_root_resolved}")

    # Align in index order (deterministic).
    env_ids: List[int] = []
    obj_ids: List[int] = []
    attr_ids: List[int] = []
    pair_ids: List[int] = []
    missing_env = 0
    for r in rows:
        if r.sample_id not in env_by_sid:
            missing_env += 1
            continue
        env_ids.append(int(env_by_sid[r.sample_id]))
        obj_ids.append(int(r.obj_id))
        attr_ids.append(int(r.attr_id))
        pair_ids.append(int(r.pair_id))
    if missing_env:
        raise EnvDiagnosticsError(f"env_ids.csv missing {missing_env} sample_ids present in index; aborting.")

    env_ids_arr = np.array(env_ids, dtype=np.int64)
    obj_ids_arr = np.array(obj_ids, dtype=np.int64)
    attr_ids_arr = np.array(attr_ids, dtype=np.int64)
    pair_ids_arr = np.array(pair_ids, dtype=np.int64)

    grids_dir = out_dir / f"grids{suffix}"
    grid_paths = write_cluster_grids(
        env_by_sample_id=env_by_sid,
        index_csv=index_csv,
        images_root=images_root_resolved,
        out_dir=grids_dir,
        n_clusters=int(n_visualize_clusters),
    )

    probe_obj = _probe_from_env_id(env_ids_arr, obj_ids_arr, seed=int(seed))
    probe_attr = _probe_from_env_id(env_ids_arr, attr_ids_arr, seed=int(seed))

    cluster_metrics_obj = _cluster_label_metrics(env_ids_arr, obj_ids_arr)
    cluster_metrics_attr = _cluster_label_metrics(env_ids_arr, attr_ids_arr)

    env_from_attr = dependency_metrics(x_ids=attr_ids_arr, y_ids=env_ids_arr)
    env_from_obj = dependency_metrics(x_ids=obj_ids_arr, y_ids=env_ids_arr)
    env_from_pair = dependency_metrics(x_ids=pair_ids_arr, y_ids=env_ids_arr)

    reasons: List[str] = []
    if probe_obj.accuracy > probe_obj.majority_accuracy + float(threshold.max_over_majority_delta):
        reasons.append(
            f"obj probe too strong: acc={probe_obj.accuracy:.4f} majority={probe_obj.majority_accuracy:.4f}"
        )
    if probe_attr.accuracy > probe_attr.majority_accuracy + float(threshold.max_over_majority_delta):
        reasons.append(
            f"attr probe too strong: acc={probe_attr.accuracy:.4f} majority={probe_attr.majority_accuracy:.4f}"
        )
    flagged = bool(reasons)

    out_dir.mkdir(parents=True, exist_ok=True)
    probe_csv = out_dir / f"probe_results{suffix}.csv"
    with probe_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target",
                "accuracy",
                "majority_accuracy",
                "n_classes",
                "n_train",
                "n_test",
                "max_over_majority_delta",
                "flagged",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for target, pr in [("obj", probe_obj), ("attr", probe_attr)]:
            writer.writerow(
                {
                    "target": target,
                    "accuracy": f"{pr.accuracy:.6f}",
                    "majority_accuracy": f"{pr.majority_accuracy:.6f}",
                    "n_classes": pr.n_classes,
                    "n_train": pr.n_train,
                    "n_test": pr.n_test,
                    "max_over_majority_delta": f"{threshold.max_over_majority_delta:.6f}",
                    "flagged": int(
                        pr.accuracy > pr.majority_accuracy + float(threshold.max_over_majority_delta)
                    ),
                }
            )

    metrics_csv = out_dir / f"cluster_label_metrics{suffix}.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target",
                "ami",
                "nmi",
                "ari",
                "purity",
                "conditional_entropy_nats",
                "conditional_entropy_normalized",
                "n_clusters",
                "n_classes",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for target, m in [("obj", cluster_metrics_obj), ("attr", cluster_metrics_attr)]:
            writer.writerow(
                {
                    "target": target,
                    "ami": f"{m.ami:.6f}",
                    "nmi": f"{m.nmi:.6f}",
                    "ari": f"{m.ari:.6f}",
                    "purity": f"{m.purity:.6f}",
                    "conditional_entropy_nats": f"{m.conditional_entropy_nats:.6f}",
                    "conditional_entropy_normalized": f"{m.conditional_entropy_normalized:.6f}",
                    "n_clusters": m.n_clusters,
                    "n_classes": m.n_classes,
                }
            )

    dep_csv = out_dir / f"env_dependency_metrics{suffix}.csv"
    with dep_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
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
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for x_name, dm in [
            ("attr", env_from_attr),
            ("obj", env_from_obj),
            ("pair", env_from_pair),
        ]:
            writer.writerow(
                {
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
                }
            )

    report = EnvDiagnosticsReport(
        probe_obj=probe_obj,
        probe_attr=probe_attr,
        cluster_metrics_obj=cluster_metrics_obj,
        cluster_metrics_attr=cluster_metrics_attr,
        env_from_attr=env_from_attr,
        env_from_obj=env_from_obj,
        env_from_pair=env_from_pair,
        threshold=threshold,
        flagged=flagged,
        flag_reasons=reasons,
    )

    report_json = out_dir / f"diagnostics{suffix}.json"
    report_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "env_csv": str(env_csv),
                "index_csv": str(index_csv),
                "images_root": str(images_root_resolved),
                "tag": effective_tag,
                "grids_dir": str(grids_dir),
                "grid_images": [p.name for p in grid_paths],
                "threshold": {"max_over_majority_delta": threshold.max_over_majority_delta},
                "probe": {
                    "obj": report.probe_obj.__dict__,
                    "attr": report.probe_attr.__dict__,
                },
                "cluster_label_metrics": {
                    "obj": report.cluster_metrics_obj.__dict__,
                    "attr": report.cluster_metrics_attr.__dict__,
                },
                "env_dependency_metrics": {
                    "env_from_attr": report.env_from_attr.__dict__,
                    "env_from_obj": report.env_from_obj.__dict__,
                    "env_from_pair": report.env_from_pair.__dict__,
                },
                "flagged": report.flagged,
                "flag_reasons": report.flag_reasons,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    if flagged:
        (out_dir / f"FLAGGED{suffix}").write_text("\n".join(reasons) + "\n", encoding="utf-8")

    return report
