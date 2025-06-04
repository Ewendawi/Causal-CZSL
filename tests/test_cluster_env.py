import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from CausalCZSL.features.index import build_mit_states_index
from scripts import cluster_env as cluster_env_mod
from scripts import extract_features as extract_features_mod


class TestClusterEnv(unittest.TestCase):
    def _write_fake_dataset(self, root: Path) -> None:
        images = root / "images"
        for cls in ["old car", "old boat", "shiny car"]:
            (images / cls).mkdir(parents=True, exist_ok=True)
        for name, payload in [
            ("old car/1.jpg", b"img-1"),
            ("old car/2.jpg", b"img-2"),
            ("old boat/3.jpg", b"img-3"),
            ("old boat/4.jpg", b"img-4"),
            ("shiny car/5.jpg", b"img-5"),
            ("shiny car/6.jpg", b"img-6"),
        ]:
            (images / name).write_bytes(payload)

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

    def _run_cluster_env(self, args: list[str]) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["scripts.cluster_env", *args]
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    rc = int(cluster_env_mod.main())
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

    def _read_env_ids(self, path: Path) -> dict[int, int]:
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            out: dict[int, int] = {}
            for row in reader:
                out[int(row["sample_id"])] = int(row["env_cluster"])
        return out

    def test_cluster_env_determinism_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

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
                    "3",
                ]
            )
            self.assertEqual(rc1, 0, msg=out1)

            out_a = td_path / "env_a"
            out_b = td_path / "env_b"
            rc2, out2 = self._run_cluster_env(
                [
                    "--features",
                    str(cache_dir),
                    "--pca-dim",
                    "4",
                    "--k",
                    "2",
                    "--seed",
                    "0",
                    "--out",
                    str(out_a),
                ]
            )
            self.assertEqual(rc2, 0, msg=out2)
            self.assertIn("variance_explained_sum", out2)
            self.assertIn("inertia", out2)

            rc3, out3 = self._run_cluster_env(
                [
                    "--features",
                    str(cache_dir),
                    "--pca-dim",
                    "4",
                    "--k",
                    "2",
                    "--seed",
                    "0",
                    "--out",
                    str(out_b),
                ]
            )
            self.assertEqual(rc3, 0, msg=out3)

            tag = "seed0_pca4_k2"
            env_a = self._read_env_ids(out_a / f"env_ids_{tag}.csv")
            env_b = self._read_env_ids(out_b / f"env_ids_{tag}.csv")
            self.assertEqual(env_a, env_b)

            manifest = json.loads((out_a / f"manifest_{tag}.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["seed"], 0)
            self.assertEqual(manifest["pca"]["dim"], 4)
            self.assertIn("variance_explained_ratio_sum", manifest["pca"])
            self.assertEqual(manifest["kmeans"]["k"], 2)
            self.assertIn("inertia", manifest["kmeans"])

            header = (out_a / f"env_ids_{tag}.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("sample_id", header)
            self.assertIn("env_cluster", header)

    def test_cluster_env_supports_sweeps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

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
                    "4",
                ]
            )
            self.assertEqual(rc1, 0, msg=out1)

            out_dir = td_path / "env_sweep"
            rc2, out2 = self._run_cluster_env(
                [
                    "--features",
                    str(cache_dir),
                    "--pca-dim",
                    "3",
                    "4",
                    "--k",
                    "2",
                    "3",
                    "--seed",
                    "0",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc2, 0, msg=out2)

            for pca_dim in [3, 4]:
                for k in [2, 3]:
                    tag = f"seed0_pca{pca_dim}_k{k}"
                    self.assertTrue((out_dir / f"env_ids_{tag}.csv").exists())
                    self.assertTrue((out_dir / f"manifest_{tag}.json").exists())

    def test_cluster_env_allows_index_override_when_identical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)
            index_copy = td_path / "mit_states_index_copy.csv"
            index_copy.write_bytes(index_csv.read_bytes())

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
                    "3",
                ]
            )
            self.assertEqual(rc1, 0, msg=out1)

            out_dir = td_path / "env_idx_override"
            rc2, out2 = self._run_cluster_env(
                [
                    "--features",
                    str(cache_dir),
                    "--index",
                    str(index_copy),
                    "--pca-dim",
                    "4",
                    "--k",
                    "2",
                    "--seed",
                    "0",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc2, 0, msg=out2)
            tag = "seed0_pca4_k2"
            self.assertTrue((out_dir / f"env_ids_{tag}.csv").exists())
            self.assertTrue((out_dir / f"manifest_{tag}.json").exists())
