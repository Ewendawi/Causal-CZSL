from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from CausalCZSL.features.index import load_mit_states_index
from CausalCZSL.splits.bias_split import BiasSplitConfig, BiasSplitError, write_bias_split_artifacts
from CausalCZSL.splits.split_csv import SplitSpec, assign_splits, write_split_csv
from CausalCZSL.splits.verify import SplitVerificationError, verify_bias_split


def load_config(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except Exception:
            return _load_simple_yaml(path.read_text(encoding="utf-8"))
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raise ValueError(f"Unsupported config extension: {path.suffix}")


def _load_simple_yaml(text: str) -> Dict[str, Any]:
    """Very small YAML subset parser: top-level `key: value` scalars only."""

    def parse_scalar(raw: str) -> Any:
        s = raw.strip()
        if not s:
            return ""
        if s.startswith(("'", '"')) and s.endswith(("'", '"')) and len(s) >= 2:
            return s[1:-1]
        low = s.lower()
        if low in {"true", "yes", "on"}:
            return True
        if low in {"false", "no", "off"}:
            return False
        if low in {"null", "none", "~"}:
            return None
        try:
            if "." in s or "e" in low:
                return float(s)
            return int(s)
        except Exception:  # noqa: BLE001
            return s

    out: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Unsupported YAML line (expected key: value): {raw_line}")
        key, value = line.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty YAML key in line: {raw_line}")
        out[key] = parse_scalar(value)
    return out


def _resolve_path(value: Union[str, Path], *, base_dir: Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _get_job_and_mode(cfg: Mapping[str, Any]) -> Tuple[str, Mapping[str, Any]]:
    mode = cfg.get("command", None) or cfg.get("mode", None) or cfg.get("kind", None)
    if not mode:
        raise SystemExit("[splits] config missing 'command' (expected: csv|bias)")
    mode_str = str(mode).strip().lower()
    if mode_str not in {"csv", "bias"}:
        raise SystemExit(f"[splits] unsupported command: {mode} (expected: csv|bias)")

    # Optional nesting: allow {csv: {...}} or {bias: {...}}.
    if mode_str in cfg and isinstance(cfg[mode_str], Mapping):
        return mode_str, cfg[mode_str]  # type: ignore[return-value]
    return mode_str, cfg


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Split builders (config-only).")
    p.add_argument("--config", type=Path, help="Path to a split job config (command=csv|bias).")
    return p.parse_args(argv)


def _run_from_config(config_path: Path, cfg: Dict[str, Any] = None) -> int:
    config_path = Path(config_path)
    base_dir = config_path.parent.resolve()
    if cfg is None:
        cfg = load_config(config_path)
    mode, job = _get_job_and_mode(cfg)

    if mode == "csv":
        dataset = str(job.get("dataset", "mit_states"))
        index = Path(job.get("index", "data/mit_states/mit_states_index.csv"))
        out = Path(job.get("out", "data/mit_states"))
        seed = int(job.get("seed", 0))
        strategy = str(job.get("strategy", "by_pair"))
        val_frac = float(job.get("val_frac", job.get("val-frac", 0.1)))
        test_frac = float(job.get("test_frac", job.get("test-frac", 0.1)))
        with_key = str(job.get("with_key", job.get("with-key", "pair")))

        if dataset != "mit_states":
            raise SystemExit(f"Unsupported dataset: {dataset}")
        rows = load_mit_states_index(index)
        spec = SplitSpec(strategy=strategy, seed=seed, val_frac=val_frac, test_frac=test_frac)
        splits, meta = assign_splits(rows, spec)
        key_column = None if with_key == "none" else str(with_key)

        csv_path = out / f"{dataset}_splits.csv"
        write_split_csv(csv_path, rows, splits, key_column=key_column)
        (csv_path.with_suffix(".meta.json")).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[splits csv] wrote: {csv_path}")
        print(f"[splits csv] counts: {meta['split_counts']}")
        return 0

    if mode == "bias":
        env = Path(job.get("env", "")) 
        index = Path(job.get("index", ""))
        out = Path(job.get("out", ""))
        if env is None or index is None or out is None:
            raise SystemExit("[splits] bias config requires: env, index, out")

        seed = int(job.get("seed", 0))

        split_cfg = job
        cfg = BiasSplitConfig.from_dict(split_cfg)

        try:
            artifacts = write_bias_split_artifacts(
                env_csv=env,
                index_csv=index,
                out_dir=out,
                cfg=cfg,
                seed=int(seed),
            )
            verify_bias_split(
                split_json=artifacts["split_json"],
                index_csv=index,
                env_csv=env,
                min_train_per_pair=int(cfg.min_train_per_pair),
                min_ood_per_pair=int(cfg.min_ood_per_pair),
            )
        except (BiasSplitError, SplitVerificationError) as e:
            raise SystemExit(str(e)) from e

        print(f"[splits bias] wrote: {artifacts['split_json']}")
        print(f"[splits bias] wrote: {artifacts['stats_json']}")
        print(f"[splits bias] wrote: {artifacts['pair_stats_csv']}")
        print("[splits bias] verify: OK")
        return 0

    raise SystemExit(f"Unknown command: {mode}")


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    cfg = None

    # Test mode: use built-in test configs.
    # args.config = Path("configs/splits_csv_mit_states.yaml")
    args.config = Path("configs/splits_bias_job_k15.yaml")
    # cfg = load_config(args.config)
    # cfg["out"] = "data/mit_states/splits_test/"

    if not args.config:
        raise SystemExit("Missing required argument: --config PATH")

    return _run_from_config(args.config, cfg=cfg)


if __name__ == "__main__":
    raise SystemExit(main())
