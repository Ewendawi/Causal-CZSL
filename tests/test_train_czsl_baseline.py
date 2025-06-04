import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

try:
    import torch
    from CausalCZSL.features.cache import CacheSpec, write_cache
    from CausalCZSL.features.index import file_sha256
    from CausalCZSL.models.czsl_baseline import CZSLBaseline
    from CausalCZSL.splits.split_csv import SplitSpec, assign_splits, write_split_csv
    from CausalCZSL.train.dataset import TrainingDataset
    from scripts import train as train_mod
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    CacheSpec = None  # type: ignore[assignment]
    write_cache = None  # type: ignore[assignment]
    file_sha256 = None  # type: ignore[assignment]
    CZSLBaseline = None  # type: ignore[assignment]
    SplitSpec = None  # type: ignore[assignment]
    assign_splits = None  # type: ignore[assignment]
    write_split_csv = None  # type: ignore[assignment]
    TrainingDataset = None  # type: ignore[assignment]
    train_mod = None  # type: ignore[assignment]


def _write_index_from_arrays(path: Path, *, attr_ids: np.ndarray, obj_ids: np.ndarray, pair_ids: np.ndarray) -> None:
    n = int(pair_ids.shape[0])
    lines = ["sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n"]
    for i in range(n):
        a = int(attr_ids[i])
        o = int(obj_ids[i])
        p = int(pair_ids[i])
        lines.append(f"{i},x/{i}.jpg,a{a},o{o},{a},{o},a{a}::o{o},{p}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _make_training_dataset(
    td_path: Path,
    *,
    embeddings: np.ndarray,
    attr_ids: np.ndarray,
    obj_ids: np.ndarray,
    pair_ids: np.ndarray,
    split_seed: int = 0,
    normalize_image_embeddings: bool = False,
) -> tuple[TrainingDataset, dict[str, str]]:
    index_csv = td_path / "mit_states_index.csv"
    cache_dir = td_path / "cache"
    split_csv = td_path / "splits.csv"

    _write_index_from_arrays(index_csv, attr_ids=attr_ids, obj_ids=obj_ids, pair_ids=pair_ids)
    spec = CacheSpec(
        dataset="mit_states",
        index_sha256=file_sha256(index_csv),
        seed=0,
        backbone_name="clip_vit_b16",
        backend="hash",
        preprocess="unit_test",
        embedding_dim=int(embeddings.shape[1]),
        dtype="float32",
    )
    write_cache(cache_dir, spec, embeddings=embeddings.astype(np.float32, copy=False), index_csv=index_csv, n_forward_passes=0)

    from CausalCZSL.features.index import load_mit_states_index

    rows = load_mit_states_index(index_csv)
    splits, _ = assign_splits(rows, SplitSpec(strategy="by_pair", seed=split_seed, val_frac=0.1, test_frac=0.1))
    write_split_csv(split_csv, rows, splits, key_column="pair")

    ds = TrainingDataset(
        index_csv=index_csv,
        cache_dir=cache_dir,
        split_file=split_csv,
        env_csv=None,
        normalize_image_embeddings=bool(normalize_image_embeddings),
    )
    return ds, {"index_csv": str(index_csv), "cache_dir": str(cache_dir), "split_file": str(split_csv)}


class TestCZSLBaseline(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

    def test_composition_shape(self) -> None:
        model = CZSLBaseline.init(n_attrs=3, n_objs=4, embedding_dim=5, seed=0)
        out = model.compose(
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([2, 3], dtype=torch.long),
        )
        self.assertEqual(out.shape, (2, 5))

    def test_synthetic_training_improves_and_fits(self) -> None:
        rng = np.random.default_rng(0)
        n_attrs, n_objs, d = 10, 10, 32
        pair_attr = np.repeat(np.arange(n_attrs, dtype=np.int64), n_objs)
        pair_obj = np.tile(np.arange(n_objs, dtype=np.int64), n_attrs)

        gt_attr = rng.standard_normal((n_attrs, d)).astype(np.float32)
        gt_obj = rng.standard_normal((n_objs, d)).astype(np.float32)
        gt_pairs = gt_attr[pair_attr] + gt_obj[pair_obj]
        gt_pairs = gt_pairs / np.linalg.norm(gt_pairs, axis=1, keepdims=True).clip(1e-12, None)

        n = 600
        y = rng.integers(0, n_attrs * n_objs, size=(n,), dtype=np.int64)
        x = gt_pairs[y] + 0.01 * rng.standard_normal((n, d)).astype(np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12, None)

        with tempfile.TemporaryDirectory() as td:
            from CausalCZSL.train.train_czsl import train_baseline_czsl

            ds, _paths = _make_training_dataset(
                Path(td),
                embeddings=x,
                attr_ids=pair_attr[y],
                obj_ids=pair_obj[y],
                pair_ids=y,
                split_seed=0,
                normalize_image_embeddings=True,
            )
            cfg = {
                "seed": 0,
                "device": "cpu",
                "epochs": 10,
                "batch_size": 128,
                "lr": 0.2,
                "weight_decay": 0.0,
                "temperature": 0.1,
                "patience": 0,
                "normalize_pair_embeddings": True,
            }
            metrics = train_baseline_czsl(dataset=ds, config=cfg, run_dir=Path(td) / "run")

        history = metrics["history"]
        self.assertGreater(history[0]["train_loss"], history[-1]["train_loss"])
        self.assertLess(metrics["train"]["loss"], 0.5)
        self.assertGreater(metrics["train"]["top1"], 0.9)


class TestTrainScript(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

    def _run_train_cfg(self, cfg: dict, *, seed: int | None = None, limit_stratified: int | None = None) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            try:
                rc = int(train_mod.train(cfg, seed=seed, limit_stratified=limit_stratified))
            except SystemExit as e:
                if isinstance(e.code, int) or e.code is None:
                    rc = int(e.code or 0)
                else:
                    rc = 1
                    buf_err.write(str(e.code))
                    if not str(e.code).endswith("\n"):
                        buf_err.write("\n")
        return rc, buf_out.getvalue() + buf_err.getvalue()

    def _write_fake_index(self, path: Path, *, n: int, n_attrs: int, n_objs: int) -> None:
        rng = np.random.default_rng(0)
        attr = rng.integers(0, n_attrs, size=(n,), dtype=np.int64)
        obj = rng.integers(0, n_objs, size=(n,), dtype=np.int64)
        pair = attr * n_objs + obj

        lines = [
            "sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n",
        ]
        for i in range(n):
            lines.append(
                f"{i},x/{i}.jpg,a{int(attr[i])},o{int(obj[i])},{int(attr[i])},{int(obj[i])},"
                f"a{int(attr[i])}::o{int(obj[i])},{int(pair[i])}\n"
            )
        path.write_text("".join(lines), encoding="utf-8")

    def _write_fake_index_no_split(self, path: Path, *, n: int, n_attrs: int, n_objs: int) -> None:
        self._write_fake_index(path, n=n, n_attrs=n_attrs, n_objs=n_objs)

    def test_train_writes_metrics_and_is_stable_across_two_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "mit_states_index.csv"
            cache_dir = td_path / "cache"
            self._write_fake_index(index_csv, n=500, n_attrs=10, n_objs=10)

            rng = np.random.default_rng(123)
            embeddings = rng.standard_normal((500, 32)).astype(np.float32)
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-12, None)

            spec = CacheSpec(
                dataset="mit_states",
                index_sha256=file_sha256(index_csv),
                seed=0,
                backbone_name="clip_vit_b16",
                backend="hash",
                preprocess="unit_test",
                embedding_dim=32,
                dtype="float32",
            )
            write_cache(cache_dir, spec, embeddings=embeddings, index_csv=index_csv, n_forward_passes=0)

            for seed in (0, 1):
                run_dir = td_path / f"runs_seed{seed}"
                split_csv = td_path / f"splits_seed{seed}.csv"

                from CausalCZSL.features.index import load_mit_states_index

                rows = load_mit_states_index(index_csv)
                splits, _ = assign_splits(rows, SplitSpec(strategy="by_pair", seed=seed, val_frac=0.1, test_frac=0.1))
                write_split_csv(split_csv, rows, splits, key_column="pair")

                cfg = {
                    "dataset": "mit_states",
                    "index_csv": str(index_csv),
                    "cache_dir": str(cache_dir),
                    "run_dir": str(run_dir),
                    "split_file": str(split_csv),
                    "seed": seed,
                    "epochs": 2,
                    "batch_size": 128,
                    "lr": 0.2,
                    "patience": 0,
                    "normalize_image_embeddings": True,
                    "normalize_pair_embeddings": True,
                }

                rc, out = self._run_train_cfg(cfg)
                self.assertEqual(rc, 0, msg=out)

                run_subdir = run_dir / f"mit_states_seed{seed}"
                metrics_path = run_subdir / "metrics.json"
                self.assertTrue(metrics_path.exists())
                report = json.loads(metrics_path.read_text(encoding="utf-8"))
                train_loss = float(report["metrics"]["train"]["loss"])
                self.assertTrue(np.isfinite(train_loss))

    def test_train_works_with_index_without_splits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "mit_states_index.csv"
            cache_dir = td_path / "cache"
            self._write_fake_index_no_split(index_csv, n=200, n_attrs=6, n_objs=6)

            rng = np.random.default_rng(123)
            embeddings = rng.standard_normal((200, 16)).astype(np.float32)
            embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-12, None)

            spec = CacheSpec(
                dataset="mit_states",
                index_sha256=file_sha256(index_csv),
                seed=0,
                backbone_name="clip_vit_b16",
                backend="hash",
                preprocess="unit_test",
                embedding_dim=16,
                dtype="float32",
            )
            write_cache(cache_dir, spec, embeddings=embeddings, index_csv=index_csv, n_forward_passes=0)

            run_dir = td_path / "runs"
            split_csv = td_path / "splits.csv"

            from CausalCZSL.features.index import load_mit_states_index

            rows = load_mit_states_index(index_csv)
            splits, _ = assign_splits(rows, SplitSpec(strategy="by_pair", seed=0, val_frac=0.1, test_frac=0.1))
            write_split_csv(split_csv, rows, splits, key_column="pair")

            cfg = "\n".join(
                [
                    "dataset: mit_states",
                    f"index_csv: {index_csv}",
                    f"cache_dir: {cache_dir}",
                    f"run_dir: {run_dir}",
                    f"split_file: {split_csv}",
                    "seed: 0",
                    "epochs: 1",
                    "batch_size: 64",
                    "lr: 0.2",
                    "patience: 0",
                    "normalize_image_embeddings: true",
                    "normalize_pair_embeddings: true",
                    "",
                ]
            )
            cfg_path = td_path / "cfg.yaml"
            cfg_path.write_text(cfg, encoding="utf-8")

            cfg_dict = {
                "dataset": "mit_states",
                "index_csv": str(index_csv),
                "cache_dir": str(cache_dir),
                "run_dir": str(run_dir),
                "split_file": str(split_csv),
                "seed": 0,
                "epochs": 1,
                "batch_size": 64,
                "lr": 0.2,
                "patience": 0,
                "normalize_image_embeddings": True,
                "normalize_pair_embeddings": True,
            }
            rc, out = self._run_train_cfg(cfg_dict, limit_stratified=50)
            self.assertEqual(rc, 0, msg=out)

            run_subdir = run_dir / "mit_states_seed0"
            resolved = json.loads((run_subdir / "config_resolved.json").read_text(encoding="utf-8"))
            self.assertEqual(int(resolved["_resolved"]["limit_stratified"]), 50)


if __name__ == "__main__":
    unittest.main()
