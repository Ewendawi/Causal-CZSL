import json
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from CausalCZSL.features.index import build_mit_states_index
from scripts import extract_features as extract_features_mod


class TestExtractFeaturesCache(unittest.TestCase):
    def _write_fake_dataset(self, root: Path) -> None:
        images = root / "images"
        (images / "old car").mkdir(parents=True, exist_ok=True)
        (images / "shiny car").mkdir(parents=True, exist_ok=True)

        (images / "old car" / "1.jpg").write_bytes(b"img-1")
        (images / "old car" / "2.jpg").write_bytes(b"img-2")
        (images / "shiny car" / "3.jpg").write_bytes(b"img-3")

    def _run_extract_features(self, args: list[str]) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["scripts.extract_features", *args]
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    rc = int(extract_features_mod.main())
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

    def test_cache_determinism_and_reuse_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

            # check index_csv exists
            self.assertTrue(index_csv.exists())

            cache_dir = td_path / "cache"

            rc1, out1 = self._run_extract_features(
                [
                    "--dataset",
                    "mit_states",
                    "--root",
                    str(dataset_root),
                    "--index",
                    str(index_csv),
                    "--cache",
                    str(cache_dir),
                    "--seed",
                    "0",
                    "--backend",
                    "hash",
                    "--batch-size",
                    "2",
                ]
            )
            self.assertEqual(rc1, 0, msg=out1)
            self.assertIn("wrote cache", out1)

            emb_path = cache_dir / "embeddings.npy"
            meta_path = cache_dir / "metadata.json"
            self.assertTrue(emb_path.exists())
            self.assertTrue(meta_path.exists())

            b1 = emb_path.read_bytes()
            arr1 = np.load(emb_path)
            self.assertEqual(arr1.shape[0], 3)

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["dataset"], "mit_states")
            self.assertIn("index_sha256", meta)
            self.assertIn("versions", meta)
            self.assertIn("backbone", meta)
            self.assertIn("preprocess", meta)
            self.assertEqual(meta["embedding_dim"], int(arr1.shape[1]))

            rc2, out2 = self._run_extract_features(
                [
                    "--dataset",
                    "mit_states",
                    "--root",
                    str(dataset_root),
                    "--index",
                    str(index_csv),
                    "--cache",
                    str(cache_dir),
                    "--seed",
                    "0",
                    "--backend",
                    "hash",
                    "--batch-size",
                    "2",
                ]
            )
            self.assertEqual(rc2, 0, msg=out2)
            self.assertIn("cache hit", out2)
            self.assertIn("0 forward passes", out2)
            self.assertEqual(b1, emb_path.read_bytes())
            np.testing.assert_allclose(arr1, np.load(emb_path))

            emb_path.write_bytes(b"corrupt")
            rc3, out3 = self._run_extract_features(
                [
                    "--dataset",
                    "mit_states",
                    "--root",
                    str(dataset_root),
                    "--index",
                    str(index_csv),
                    "--cache",
                    str(cache_dir),
                    "--seed",
                    "0",
                    "--backend",
                    "hash",
                    "--batch-size",
                    "2",
                ]
            )
            self.assertEqual(rc3, 0, msg=out3)
            self.assertIn("cache invalid", out3)
            arr3 = np.load(emb_path)
            np.testing.assert_allclose(arr1, arr3)

    def test_limit_controls_sample_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

            cache_dir = td_path / "cache_limit_2"
            rc, out = self._run_extract_features(
                [
                    "--dataset",
                    "mit_states",
                    "--root",
                    str(dataset_root),
                    "--index",
                    str(index_csv),
                    "--cache",
                    str(cache_dir),
                    "--seed",
                    "0",
                    "--backend",
                    "hash",
                    "--batch-size",
                    "2",
                    "--limit",
                    "2",
                ]
            )
            self.assertEqual(rc, 0, msg=out)

            emb_path = cache_dir / "embeddings.npy"
            meta_path = cache_dir / "metadata.json"
            arr = np.load(emb_path)
            self.assertEqual(arr.shape[0], 2)

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["n_samples"], 2)

    def test_limit_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

            cache_dir = td_path / "cache_bad_limit"
            rc, out = self._run_extract_features(
                [
                    "--dataset",
                    "mit_states",
                    "--root",
                    str(dataset_root),
                    "--index",
                    str(index_csv),
                    "--cache",
                    str(cache_dir),
                    "--seed",
                    "0",
                    "--backend",
                    "hash",
                    "--batch-size",
                    "2",
                    "--limit",
                    "0",
                ]
            )
            self.assertNotEqual(rc, 0)
            self.assertIn("--limit must be positive", out)


if __name__ == "__main__":
    unittest.main()
