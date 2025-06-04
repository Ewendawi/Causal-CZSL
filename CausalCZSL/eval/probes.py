from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


def _majority_accuracy(y: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if y.size == 0:
        return 0.0
    vals, counts = np.unique(y, return_counts=True)
    if vals.size == 0:
        return 0.0
    return float(np.max(counts) / max(int(y.size), 1))


def _train_val_split(n: int, *, seed: int, val_frac: float) -> Tuple[np.ndarray, np.ndarray]:
    if n <= 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    if not (0.0 < float(val_frac) < 1.0):
        raise ValueError("val_frac must be in (0,1)")
    rng = np.random.default_rng(int(seed))
    idx = np.arange(int(n), dtype=np.int64)
    rng.shuffle(idx)
    n_val = max(1, int(round(float(val_frac) * float(n))))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    if train_idx.size == 0:
        train_idx = val_idx
    return train_idx, val_idx


@dataclass(frozen=True)
class ProbeResult:
    accuracy: float
    majority_accuracy: float
    n_train: int
    n_val: int
    extra: Dict[str, Any]


def probe_env_from_rep(
    rep: np.ndarray,
    env_ids: np.ndarray,
    *,
    seed: int,
    val_frac: float = 0.2,
    max_iter: int = 200,
) -> ProbeResult:
    rep = np.asarray(rep, dtype=np.float32)
    env_ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
    if rep.ndim != 2:
        raise ValueError(f"rep must be 2D [N,D], got {tuple(rep.shape)}")
    if rep.shape[0] != int(env_ids.size):
        raise ValueError("rep and env_ids must have the same number of rows")
    if int(np.unique(env_ids).size) <= 1:
        return ProbeResult(
            accuracy=1.0,
            majority_accuracy=1.0,
            n_train=int(env_ids.size),
            n_val=0,
            extra={"note": "only one env id present"},
        )

    train_idx, val_idx = _train_val_split(int(env_ids.size), seed=int(seed), val_frac=float(val_frac))
    y_train = env_ids[train_idx]
    y_val = env_ids[val_idx]

    majority = _majority_accuracy(y_val)

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"scikit-learn is required for env|rep probe: {e}") from e

    clf = make_pipeline(
        StandardScaler(with_mean=True, with_std=True),
        LogisticRegression(
            random_state=int(seed),
            max_iter=int(max_iter),
            multi_class="auto",
            solver="lbfgs",
            n_jobs=1,
        ),
    )
    clf.fit(rep[train_idx], y_train)
    pred = clf.predict(rep[val_idx])
    acc = float(np.mean((pred.astype(np.int64) == y_val).astype(np.float32)))

    return ProbeResult(
        accuracy=acc,
        majority_accuracy=float(majority),
        n_train=int(train_idx.size),
        n_val=int(val_idx.size),
        extra={"model": "logreg", "val_frac": float(val_frac)},
    )


def probe_label_from_env(
    env_ids: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    val_frac: float = 0.2,
) -> ProbeResult:
    """
    Predict a label from categorical env id using an env->majority(label) lookup table.
    Deterministic and extremely fast; serves as a strong "leakage" signal.
    """
    env_ids = np.asarray(env_ids, dtype=np.int64).reshape(-1)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if env_ids.size != labels.size:
        raise ValueError("env_ids and labels must have the same length")
    if env_ids.size == 0:
        return ProbeResult(accuracy=0.0, majority_accuracy=0.0, n_train=0, n_val=0, extra={})

    train_idx, val_idx = _train_val_split(int(env_ids.size), seed=int(seed), val_frac=float(val_frac))
    e_tr = env_ids[train_idx]
    y_tr = labels[train_idx]
    e_va = env_ids[val_idx]
    y_va = labels[val_idx]

    # lookup: env -> most common label in train
    mapping: dict[int, int] = {}
    for e in np.unique(e_tr):
        yy = y_tr[e_tr == e]
        vals, counts = np.unique(yy, return_counts=True)
        mapping[int(e)] = int(vals[int(np.argmax(counts))])

    global_majority = _majority_accuracy(y_va)
    # For unseen env ids, fall back to the global majority on train labels.
    vals_tr, counts_tr = np.unique(y_tr, return_counts=True)
    fallback = int(vals_tr[int(np.argmax(counts_tr))]) if vals_tr.size else 0
    pred = np.array([mapping.get(int(e), fallback) for e in e_va], dtype=np.int64)
    acc = float(np.mean((pred == y_va).astype(np.float32)))

    return ProbeResult(
        accuracy=acc,
        majority_accuracy=float(global_majority),
        n_train=int(train_idx.size),
        n_val=int(val_idx.size),
        extra={"model": "env_majority_lookup", "val_frac": float(val_frac), "n_envs_train": int(len(mapping))},
    )


def run_probe_suite(
    *,
    rep: np.ndarray,
    env_ids: np.ndarray,
    obj_ids: np.ndarray,
    attr_ids: np.ndarray,
    seed: int,
    val_frac: float = 0.2,
) -> Dict[str, Any]:
    env_from_rep = probe_env_from_rep(rep, env_ids, seed=int(seed), val_frac=float(val_frac))
    obj_from_env = probe_label_from_env(env_ids, obj_ids, seed=int(seed), val_frac=float(val_frac))
    attr_from_env = probe_label_from_env(env_ids, attr_ids, seed=int(seed), val_frac=float(val_frac))
    return {
        "seed": int(seed),
        "val_frac": float(val_frac),
        "env_from_rep": env_from_rep.__dict__,
        "obj_from_env": obj_from_env.__dict__,
        "attr_from_env": attr_from_env.__dict__,
    }

