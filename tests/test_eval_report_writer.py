import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import torch

from CausalCZSL.features.cache import CacheSpec, write_cache
from CausalCZSL.features.index import file_sha256
from CausalCZSL.splits.split_csv import SplitSpec, assign_splits, write_split_csv
from scripts import eval as eval_mod
from scripts import train as train_mod
class TestEvalReportWriter(unittest.TestCase):
    def _run_train(self, args: list[str]) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["scripts.train", *args]
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    rc = int(train_mod.main())
                except SystemExit as e:
                    if isinstance(e.code, int) or e.code is None:
                        rc = int(e.code or 0)
                    else:
                        rc = 1
                        buf_err.write(str(e.code))
                        if not str(e.code).endswith("\n"):
                            buf_err.write("\n")
        finally:
            sys.argv = old_argv
        return rc, buf_out.getvalue() + buf_err.getvalue()

    def _run_eval(self, args: list[str]) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["scripts.eval", *args]
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    rc = int(eval_mod.main())
                except SystemExit as e:
                    if isinstance(e.code, int) or e.code is None:
                        rc = int(e.code or 0)
                    else:
                        rc = 1
                        buf_err.write(str(e.code))
                        if not str(e.code).endswith("\n"):
                            buf_err.write("\n")
        finally:
            sys.argv = old_argv
        return rc, buf_out.getvalue() + buf_err.getvalue()

    def _write_fake_index(self, path: Path, *, n: int, n_attrs: int, n_objs: int, seed: int = 0) -> None:
        rng = np.random.default_rng(int(seed))
        attr = rng.integers(0, n_attrs, size=(n,), dtype=np.int64)
        obj = rng.integers(0, n_objs, size=(n,), dtype=np.int64)
        pair = attr * n_objs + obj

        lines = ["sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n"]
        for i in range(n):
            lines.append(
                f"{i},x/{i}.jpg,a{int(attr[i])},o{int(obj[i])},{int(attr[i])},{int(obj[i])},"
                f"a{int(attr[i])}::o{int(obj[i])},{int(pair[i])}\n"
            )
        path.write_text("".join(lines), encoding="utf-8")

    def test_eval_report_is_deterministic_and_contains_expected_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "mit_states_index.csv"
            cache_dir = td_path / "cache"
            split_csv = td_path / "splits.csv"
            runs_root = td_path / "runs"
            reports_root = td_path / "reports"

            self._write_fake_index(index_csv, n=300, n_attrs=8, n_objs=8, seed=0)

            rng = np.random.default_rng(123)
            embeddings = rng.standard_normal((300, 16)).astype(np.float32)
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

            from CausalCZSL.features.index import load_mit_states_index

            rows = load_mit_states_index(index_csv)
            splits, _ = assign_splits(rows, SplitSpec(strategy="by_pair", seed=0, val_frac=0.1, test_frac=0.1))
            write_split_csv(split_csv, rows, splits, key_column="pair")

            cfg_text = "\n".join(
                [
                    "dataset: mit_states",
                    f"index_csv: {index_csv}",
                    f"cache_dir: {cache_dir}",
                    f"run_dir: {runs_root}",
                    f"split_csv: {split_csv}",
                    "seed: 0",
                    "epochs: 1",
                    "batch_size: 128",
                    "lr: 0.2",
                    "patience: 0",
                    "normalize_image_embeddings: true",
                    "normalize_pair_embeddings: true",
                    "eval_bias_min: -1.0",
                    "eval_bias_max: 1.0",
                    "eval_bias_steps: 5",
                    "",
                ]
            )
            cfg_path = td_path / "cfg.yaml"
            cfg_path.write_text(cfg_text, encoding="utf-8")

            rc_train, out_train = self._run_train(["--config", str(cfg_path)])
            self.assertEqual(rc_train, 0, msg=out_train)

            run_dir = runs_root / "mit_states_seed0"
            self.assertTrue((run_dir / "model_best.npz").exists())
            self.assertTrue((run_dir / "config_resolved.json").exists())

            out1 = reports_root / "report1.json"
            out2 = reports_root / "report2.json"
            cfg1 = td_path / "eval1.json"
            cfg2 = td_path / "eval2.json"
            cfg1.write_text(
                json.dumps(
                    {
                        "run_dir": str(run_dir),
                        "index_csv": str(index_csv),
                        "cache_dir": str(cache_dir),
                        "split_csv": str(split_csv),
                        "out": str(out1),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            cfg2.write_text(
                json.dumps(
                    {
                        "run_dir": str(run_dir),
                        "index_csv": str(index_csv),
                        "cache_dir": str(cache_dir),
                        "split_csv": str(split_csv),
                        "out": str(out2),
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            rc1, out_eval_1 = self._run_eval(["--config", str(cfg1)])
            rc2, out_eval_2 = self._run_eval(["--config", str(cfg2)])
            self.assertEqual(rc1, 0, msg=out_eval_1)
            self.assertEqual(rc2, 0, msg=out_eval_2)

            b1 = out1.read_bytes()
            b2 = out2.read_bytes()
            self.assertEqual(b1, b2)

            report = json.loads(out1.read_text(encoding="utf-8"))
            self.assertIn("metrics", report)
            self.assertIn("split_stats", report)
            self.assertIn("split_counts", report["split_stats"])

            val = report["metrics"]["val"]
            self.assertTrue(np.isfinite(float(val["top1"])))
            self.assertTrue(np.isfinite(float(val["loss"])))
            self.assertIn("gzsl", report["metrics"])
            self.assertIn("auc_su", report["metrics"]["gzsl"]["val"])


if __name__ == "__main__":
    unittest.main()
