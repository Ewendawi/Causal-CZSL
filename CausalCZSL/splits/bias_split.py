from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from CausalCZSL.features.index import MitStatesIndexRow, load_mit_states_index


class BiasSplitError(RuntimeError):
    pass


@dataclass(frozen=True)
class BiasSplitConfig:
    """
    Generate a split biased by environment clusters with an OOD partition.

    Definitions:
      - train/val/id_test come from the chosen "train envs" per (attr,obj) pair.
      - ood_test comes from disjoint "ood envs" per (attr,obj) pair (when feasible).
      - Pairs that cannot satisfy OOD constraints can still contribute to train/val/id_test.
    """

    min_train_per_pair: int = 5
    min_ood_per_pair: int = 5
    max_train_envs: int = 1
    val_frac: float = 0.10
    id_test_frac: float = 0.10
    fail_on_problematic_pairs: bool = False
    require_ood_pairs: bool = True
    # Optional: hold out some pairs entirely as CZSL unseen-pair test.
    # These samples will be labeled as split="test" in the output JSON, and the held-out pairs
    # will not contribute to train/val/id_test/ood_test.
    czsl_test_pair_frac: float = 0.0
    czsl_test_n_pairs: int = 0
    czsl_test_min_samples_per_pair: int = 1

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> BiasSplitConfig:
        def get_int(key: str, default: int) -> int:
            v = d.get(key, default)
            return int(v)

        def get_float(key: str, default: float) -> float:
            v = d.get(key, default)
            return float(v)

        def get_bool(key: str, default: bool) -> bool:
            v = d.get(key, default)
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(v)
            s = str(v).strip().lower()
            if s in {"true", "yes", "on", "1"}:
                return True
            if s in {"false", "no", "off", "0"}:
                return False
            return bool(v)

        return BiasSplitConfig(
            min_train_per_pair=get_int("min_train_per_pair", 5),
            min_ood_per_pair=get_int("min_ood_per_pair", 5),
            max_train_envs=get_int("max_train_envs", 1),
            val_frac=get_float("val_frac", 0.10),
            id_test_frac=get_float("id_test_frac", 0.10),
            fail_on_problematic_pairs=get_bool("fail_on_problematic_pairs", False),
            require_ood_pairs=get_bool("require_ood_pairs", True),
            czsl_test_pair_frac=get_float("czsl_test_pair_frac", 0.0),
            czsl_test_n_pairs=get_int("czsl_test_n_pairs", 0),
            czsl_test_min_samples_per_pair=get_int("czsl_test_min_samples_per_pair", 1),
        )


def read_env_ids(env_csv: Path) -> Dict[int, int]:
    try:
        with env_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise BiasSplitError(f"Empty env CSV: {env_csv}")
            required = {"sample_id", "env_cluster"}
            missing = required - set(reader.fieldnames)
            if missing:
                raise BiasSplitError(f"env CSV missing columns {sorted(missing)}: {env_csv}")
            out: Dict[int, int] = {}
            for row in reader:
                out[int(row["sample_id"])] = int(row["env_cluster"])
            return out
    except FileNotFoundError as e:
        raise BiasSplitError(f"Missing env CSV: {env_csv}") from e


def _stable_rng(*parts: object) -> np.random.Generator:
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    seed64 = int.from_bytes(digest[:8], "big", signed=False)
    return np.random.default_rng(seed64)


def _choose_env_partition(
    counts_by_env: Sequence[Tuple[int, int]],
    *,
    min_train: int,
    min_ood: int,
    max_train_envs: int,
) -> Optional[Tuple[List[int], List[int]]]:
    """
    Pick disjoint env sets (train_envs, ood_envs) to satisfy per-pair constraints.

    Strategy:
      - Prefer small train env sets for bias (<= max_train_envs), then relax.
      - Use largest remaining envs for OOD until min_ood is met.
    """
    if min_train <= 0 or min_ood <= 0:
        raise ValueError("min_train and min_ood must be positive")
    if max_train_envs <= 0:
        raise ValueError("max_train_envs must be positive")

    ordered = sorted(counts_by_env, key=lambda kv: (-int(kv[1]), int(kv[0])))
    envs_all = [int(e) for e, _ in ordered]
    if len(envs_all) < 2:
        return None

    # Try to satisfy with bias constraint first, then relax.
    max_t = min(int(max_train_envs), len(envs_all) - 1)
    try_sizes = list(range(1, max_t + 1)) + list(range(max_t + 1, len(envs_all)))

    count_map = {int(e): int(c) for e, c in counts_by_env}
    for t_size in try_sizes:
        train_envs = envs_all[: int(t_size)]
        remaining = [e for e in envs_all if e not in set(train_envs)]
        train_count = sum(count_map[e] for e in train_envs)
        if train_count < int(min_train) or not remaining:
            continue

        # Choose OOD envs from remaining: largest first to meet min quickly.
        remaining_sorted = sorted(remaining, key=lambda e: (-count_map[e], e))
        ood_envs: list[int] = []
        ood_count = 0
        for e in remaining_sorted:
            ood_envs.append(int(e))
            ood_count += int(count_map[e])
            if ood_count >= int(min_ood):
                break
        if ood_count >= int(min_ood):
            return train_envs, ood_envs
    return None


def _ensure_fracs_ok(val_frac: float, id_test_frac: float) -> Tuple[float, float]:
    val_frac = float(val_frac)
    id_test_frac = float(id_test_frac)
    if not (0.0 <= val_frac < 1.0) or not (0.0 <= id_test_frac < 1.0) or (val_frac + id_test_frac) >= 1.0:
        raise ValueError(f"Invalid fracs: val={val_frac} id_test={id_test_frac} (require val+id_test < 1)")
    return val_frac, id_test_frac


def _split_train_candidates(
    sample_ids: Sequence[int],
    *,
    min_train: int,
    val_frac: float,
    id_test_frac: float,
    rng: np.random.Generator,
) -> Tuple[List[int], List[int], List[int]]:
    val_frac, id_test_frac = _ensure_fracs_ok(val_frac, id_test_frac)
    ids = np.asarray(list(sample_ids), dtype=np.int64)
    rng.shuffle(ids)

    n = int(ids.size)
    if n < int(min_train):
        return [], [], []

    n_val = int(np.floor(val_frac * n))
    n_id = int(np.floor(id_test_frac * n))
    n_train = n - n_val - n_id
    if n_train < int(min_train):
        # Reduce id_test, then val, to preserve min_train.
        deficit = int(min_train - n_train)
        take_from_id = min(deficit, n_id)
        n_id -= take_from_id
        deficit -= take_from_id
        n_train += take_from_id
        take_from_val = min(deficit, n_val)
        n_val -= take_from_val
        n_train += take_from_val

    if n_train < int(min_train):
        return [], [], []

    val = ids[:n_val].tolist()
    id_test = ids[n_val : n_val + n_id].tolist()
    train = ids[n_val + n_id :].tolist()
    return train, val, id_test


def generate_bias_split(
    *,
    index_rows: Sequence[MitStatesIndexRow],
    env_by_sample_id: Mapping[int, int],
    cfg: BiasSplitConfig,
    seed: int,
) -> Tuple[Dict[int, str], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Returns:
      - split_by_sample_id: sample_id -> {"train","val","id_test","ood_test","dropped"}
      - stats: JSON-serializable summary stats
      - pair_rows: per-pair rows for a CSV report
    """
    if cfg.min_train_per_pair <= 0 or cfg.min_ood_per_pair <= 0:
        raise BiasSplitError("min_train_per_pair and min_ood_per_pair must be positive")
    if cfg.max_train_envs <= 0:
        raise BiasSplitError("max_train_envs must be positive")
    _ensure_fracs_ok(cfg.val_frac, cfg.id_test_frac)

    # Group sample_ids by pair -> env.
    pair_to_env_to_sids: Dict[int, Dict[int, List[int]]] = {}
    pair_to_all_sids: Dict[int, List[int]] = {}
    pair_to_components: Dict[int, Tuple[int, int]] = {}
    missing_env = 0
    for r in index_rows:
        sid = int(r.sample_id)
        if sid not in env_by_sample_id:
            missing_env += 1
            continue
        cid = int(env_by_sample_id[sid])
        pid = int(r.pair_id)
        pair_to_env_to_sids.setdefault(pid, {}).setdefault(cid, []).append(sid)
        pair_to_all_sids.setdefault(pid, []).append(sid)
        if pid not in pair_to_components:
            pair_to_components[pid] = (int(r.attr_id), int(r.obj_id))
    if missing_env:
        raise BiasSplitError(f"env CSV missing {missing_env} sample_id rows present in the index")

    split_by_sample_id: Dict[int, str] = {int(r.sample_id): "dropped" for r in index_rows}

    # Optional: select a subset of pairs to hold out entirely as a CZSL unseen-pair test split.
    czsl_test_pairs: set[int] = set()
    if float(cfg.czsl_test_pair_frac) < 0.0:
        raise BiasSplitError(f"czsl_test_pair_frac must be >= 0, got {cfg.czsl_test_pair_frac}")
    if int(cfg.czsl_test_n_pairs) < 0:
        raise BiasSplitError(f"czsl_test_n_pairs must be >= 0, got {cfg.czsl_test_n_pairs}")
    if int(cfg.czsl_test_min_samples_per_pair) <= 0:
        raise BiasSplitError(
            f"czsl_test_min_samples_per_pair must be positive, got {cfg.czsl_test_min_samples_per_pair}"
        )

    if float(cfg.czsl_test_pair_frac) or int(cfg.czsl_test_n_pairs):
        # Determine holdout count (n_pairs wins over frac if both provided).
        n_total_pairs = int(len(pair_to_env_to_sids))
        target = int(cfg.czsl_test_n_pairs) if int(cfg.czsl_test_n_pairs) else int(np.floor(float(cfg.czsl_test_pair_frac) * n_total_pairs))
        target = max(0, min(target, n_total_pairs))

        # Compute how many pairs each attr/obj appears in (pair-level, not sample-level).
        attr_pair_counts: Dict[int, int] = {}
        obj_pair_counts: Dict[int, int] = {}
        for pid, (aid, oid) in pair_to_components.items():
            attr_pair_counts[aid] = int(attr_pair_counts.get(aid, 0)) + 1
            obj_pair_counts[oid] = int(obj_pair_counts.get(oid, 0)) + 1

        # Candidates: enough samples and not the sole carrier of an attr/obj across pairs.
        candidates: list[int] = []
        min_samples = int(cfg.czsl_test_min_samples_per_pair)
        for pid, env_to_sids in pair_to_env_to_sids.items():
            aid, oid = pair_to_components.get(int(pid), (-1, -1))
            total = sum(int(len(v)) for v in env_to_sids.values())
            if total < min_samples:
                continue
            if int(attr_pair_counts.get(int(aid), 0)) <= 1:
                continue
            if int(obj_pair_counts.get(int(oid), 0)) <= 1:
                continue
            candidates.append(int(pid))

        rng = _stable_rng("czsl_test_pairs", int(seed))
        rng.shuffle(candidates)

        # Greedily select pairs while preserving at least one pair per attr/obj.
        for pid in candidates:
            if int(len(czsl_test_pairs)) >= int(target):
                break
            aid, oid = pair_to_components[int(pid)]
            if int(attr_pair_counts.get(int(aid), 0)) <= 1:
                continue
            if int(obj_pair_counts.get(int(oid), 0)) <= 1:
                continue
            czsl_test_pairs.add(int(pid))
            attr_pair_counts[int(aid)] -= 1
            obj_pair_counts[int(oid)] -= 1

    pair_rows: List[Dict[str, Any]] = []
    problematic: List[Dict[str, Any]] = []
    n_pairs_with_ood = 0
    n_pairs_czsl_test = 0

    for pid in sorted(pair_to_env_to_sids.keys()):
        if int(pid) in czsl_test_pairs:
            for sid in pair_to_all_sids.get(int(pid), []):
                split_by_sample_id[int(sid)] = "test"
            n_pairs_czsl_test += 1
            pair_rows.append(
                {
                    "pair_id": int(pid),
                    "n_envs_total": int(len(pair_to_env_to_sids[int(pid)])),
                    "train_envs": "",
                    "ood_envs": "",
                    "n_train": 0,
                    "n_val": 0,
                    "n_id_test": 0,
                    "n_ood": 0,
                    "n_test": int(len(pair_to_all_sids.get(int(pid), []))),
                }
            )
            continue

        env_to_sids = pair_to_env_to_sids[pid]
        counts_by_env = [(int(e), int(len(sids))) for e, sids in env_to_sids.items()]
        counts_by_env.sort(key=lambda kv: (-kv[1], kv[0]))

        # Try to form an OOD partition; if not possible, still generate biased train from top envs.
        part = _choose_env_partition(
            counts_by_env,
            min_train=int(cfg.min_train_per_pair),
            min_ood=int(cfg.min_ood_per_pair),
            max_train_envs=int(cfg.max_train_envs),
        )
        if part is None:
            train_envs = [int(counts_by_env[0][0])]
            ood_envs: list[int] = []
        else:
            train_envs, ood_envs = part

        train_candidates: list[int] = []
        for e in train_envs:
            train_candidates.extend(env_to_sids.get(int(e), []))
        ood_candidates: list[int] = []
        for e in ood_envs:
            ood_candidates.extend(env_to_sids.get(int(e), []))

        rng = _stable_rng("bias_split", int(seed), int(pid))
        train_sel, val_sel, id_test_sel = _split_train_candidates(
            train_candidates,
            min_train=int(cfg.min_train_per_pair),
            val_frac=float(cfg.val_frac),
            id_test_frac=float(cfg.id_test_frac),
            rng=rng,
        )

        ood_sel: list[int] = []
        if ood_envs:
            ood_ids = np.asarray(ood_candidates, dtype=np.int64)
            rng.shuffle(ood_ids)
            ood_sel = ood_ids[: int(cfg.min_ood_per_pair)].tolist()

        eligible_for_ood = bool(ood_envs)
        if eligible_for_ood:
            if len(train_sel) < int(cfg.min_train_per_pair) or len(ood_sel) < int(cfg.min_ood_per_pair):
                problematic.append(
                    {
                        "pair_id": int(pid),
                        "reason": "cannot_satisfy_min_counts",
                        "n_envs": int(len(env_to_sids)),
                        "train_envs": ",".join(str(e) for e in train_envs),
                        "ood_envs": ",".join(str(e) for e in ood_envs),
                        "n_train_candidates": int(len(train_candidates)),
                        "n_ood_candidates": int(len(ood_candidates)),
                        "n_train": int(len(train_sel)),
                        "n_ood": int(len(ood_sel)),
                    }
                )
                # Keep as train-only (no OOD) by dropping OOD selection.
                ood_envs = []
                ood_sel = []
        else:
            # Not eligible for OOD; if even train cannot satisfy min, drop entirely.
            if len(train_sel) < int(cfg.min_train_per_pair):
                problematic.append(
                    {
                        "pair_id": int(pid),
                        "reason": "insufficient_train_in_any_env",
                        "n_envs": int(len(env_to_sids)),
                        "train_envs": ",".join(str(e) for e in train_envs),
                        "ood_envs": "",
                        "n_train_candidates": int(len(train_candidates)),
                        "n_ood_candidates": 0,
                        "n_train": int(len(train_sel)),
                        "n_ood": 0,
                    }
                )

        if ood_sel:
            n_pairs_with_ood += 1

        # Assign splits; anything not selected stays dropped.
        for sid in train_sel:
            split_by_sample_id[int(sid)] = "train"
        for sid in val_sel:
            split_by_sample_id[int(sid)] = "val"
        for sid in id_test_sel:
            split_by_sample_id[int(sid)] = "id_test"
        for sid in ood_sel:
            split_by_sample_id[int(sid)] = "ood_test"

        # Pair stats row.
        pair_rows.append(
            {
                "pair_id": int(pid),
                "n_envs_total": int(len(env_to_sids)),
                "train_envs": ",".join(str(e) for e in sorted(set(train_envs))),
                "ood_envs": ",".join(str(e) for e in sorted(set(ood_envs))),
                "n_train": int(len(train_sel)),
                "n_val": int(len(val_sel)),
                "n_id_test": int(len(id_test_sel)),
                "n_ood": int(len(ood_sel)),
                "n_test": 0,
            }
        )

    def diagnostic_table(rows: list[Dict[str, Any]], *, max_rows: int = 50) -> str:
        if not rows:
            return ""
        headers = [
            "pair_id",
            "reason",
            "n_envs",
            "train_envs",
            "ood_envs",
            "n_train_candidates",
            "n_ood_candidates",
            "n_train",
            "n_ood",
        ]
        ordered = sorted(rows, key=lambda r: int(r.get("pair_id", 0)))
        col_w = {h: len(h) for h in headers}
        for r in ordered[: int(max_rows)]:
            for h in headers:
                col_w[h] = max(col_w[h], len(str(r.get(h, ""))))
        sep = " | "
        out: list[str] = []
        out.append(sep.join(h.ljust(col_w[h]) for h in headers))
        out.append(sep.join("-" * col_w[h] for h in headers))
        for r in ordered[: int(max_rows)]:
            out.append(sep.join(str(r.get(h, "")).ljust(col_w[h]) for h in headers))
        if len(ordered) > int(max_rows):
            out.append(f"... ({len(ordered) - int(max_rows)} more)")
        return "\n".join(out)

    if bool(cfg.require_ood_pairs) and int(n_pairs_with_ood) <= 0:
        table = diagnostic_table(problematic)
        extra = f"\n\nProblematic pairs:\n{table}\n" if table else ""
        raise BiasSplitError(
            "[bias_split] No pairs could be assigned to ood_test.\n"
            "Relax constraints (e.g., min_ood_per_pair/min_train_per_pair) or verify env clustering.\n"
            + extra
        )

    # Aggregate stats.
    splits = np.asarray(list(split_by_sample_id.values()), dtype=object)
    counts = {
        k: int(np.sum(splits == k))
        for k in ["train", "val", "id_test", "ood_test", "test", "dropped"]
    }

    ood_pairs = [r for r in pair_rows if int(r["n_ood"]) > 0]
    train_counts = [int(r["n_train"]) for r in ood_pairs]
    ood_counts = [int(r["n_ood"]) for r in ood_pairs]

    schema_version = 2 if (float(cfg.czsl_test_pair_frac) or int(cfg.czsl_test_n_pairs)) else 1
    stats: Dict[str, Any] = {
        "schema_version": int(schema_version),
        "seed": int(seed),
        "config": {
            "min_train_per_pair": int(cfg.min_train_per_pair),
            "min_ood_per_pair": int(cfg.min_ood_per_pair),
            "max_train_envs": int(cfg.max_train_envs),
            "val_frac": float(cfg.val_frac),
            "id_test_frac": float(cfg.id_test_frac),
            "czsl_test_pair_frac": float(cfg.czsl_test_pair_frac),
            "czsl_test_n_pairs": int(cfg.czsl_test_n_pairs),
            "czsl_test_min_samples_per_pair": int(cfg.czsl_test_min_samples_per_pair),
        },
        "counts": counts,
        "n_pairs_total": int(len(pair_to_env_to_sids)),
        "n_pairs_with_ood": int(n_pairs_with_ood),
        "n_pairs_czsl_test": int(n_pairs_czsl_test),
        "ood_pair_train_count_min": int(min(train_counts) if train_counts else 0),
        "ood_pair_ood_count_min": int(min(ood_counts) if ood_counts else 0),
        "n_problematic_pairs": int(len(problematic)),
        "problematic_preview": problematic[:20],
    }

    if bool(cfg.fail_on_problematic_pairs) and problematic:
        table = diagnostic_table(problematic)
        raise BiasSplitError(f"[bias_split] Constraints cannot be satisfied for some pairs:\n\n{table}\n")

    return split_by_sample_id, stats, pair_rows


def write_bias_split_artifacts(
    *,
    env_csv: Path,
    index_csv: Path,
    out_dir: Path,
    cfg: BiasSplitConfig,
    seed: int,
) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env_by_sample_id = read_env_ids(env_csv)
    rows = load_mit_states_index(index_csv)

    split_by_sample_id, stats, pair_rows = generate_bias_split(
        index_rows=rows,
        env_by_sample_id=env_by_sample_id,
        cfg=cfg,
        seed=int(seed),
    )

    split_path = out_dir / f"bias_split_seed{int(seed)}.json"
    schema_version = int(stats.get("schema_version", 1))
    split_obj = {
        "schema_version": int(schema_version),
        "seed": int(seed),
        "splits": split_by_sample_id,
        "config": stats["config"],
        "env_csv": str(env_csv),
        "index_csv": str(index_csv),
    }
    split_path.write_text(json.dumps(split_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    stats_path = out_dir / f"bias_split_stats_seed{int(seed)}.json"
    stats_path.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    pair_csv = out_dir / f"bias_split_pair_stats_seed{int(seed)}.csv"
    with pair_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "pair_id",
                "n_envs_total",
                "train_envs",
                "ood_envs",
                "n_train",
                "n_val",
                "n_id_test",
                "n_ood",
                "n_test",
            ],
            lineterminator="\n",
        )
        writer.writeheader()
        for r in pair_rows:
            writer.writerow(r)

    return {"split_json": split_path, "stats_json": stats_path, "pair_stats_csv": pair_csv}
