import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from PIL import Image

from CausalCZSL.features.index import build_mit_states_index
from scripts import env_diagnostics as env_diagnostics_mod


class TestEnvDiagnostics(unittest.TestCase):
    def _write_fake_dataset(self, root: Path) -> None:
        images = root / "images"
        for cls in ["old car", "old boat", "shiny car", "old chair"]:
            (images / cls).mkdir(parents=True, exist_ok=True)

        samples = [
            ("old car/1.png", (255, 0, 0)),
            ("old car/2.png", (254, 0, 0)),
            ("old boat/3.png", (0, 255, 0)),
            ("old boat/4.png", (0, 254, 0)),
            ("shiny car/5.png", (0, 0, 255)),
            ("shiny car/6.png", (0, 0, 254)),
            ("old chair/7.png", (255, 255, 0)),
            ("old chair/8.png", (254, 254, 0)),
        ]
        for rel, color in samples:
            path = images / rel
            im = Image.new("RGB", (32, 32), color)
            im.save(path)

    def _write_env_ids_leaky(self, env_csv: Path, index_csv: Path) -> None:
        # Build env_cluster as obj_id => perfect leakage for obj probe.
        rows = []
        with index_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append((int(row["sample_id"]), int(row["obj_id"])))
        env_csv.parent.mkdir(parents=True, exist_ok=True)
        with env_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["sample_id", "env_cluster"], lineterminator="\n")
            writer.writeheader()
            for sid, cid in rows:
                writer.writerow({"sample_id": sid, "env_cluster": cid})

    def _run_env_diagnostics(self, args: list[str]) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["scripts.env_diagnostics", *args]
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                try:
                    rc = int(env_diagnostics_mod.main())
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

    def test_env_diagnostics_grids_probes_and_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dataset_root = td_path / "mit_states"
            dataset_root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(dataset_root)

            index_csv = td_path / "mit_states_index.csv"
            build_mit_states_index(dataset_root, index_csv, seed=0)

            env_csv = td_path / "env_ids.csv"
            self._write_env_ids_leaky(env_csv, index_csv)

            out_dir = td_path / "diagnostics_out"
            expected_out_dir = out_dir / env_csv.stem
            rc, out = self._run_env_diagnostics(
                [
                    "--env-dir",
                    str(env_csv.parent),
                    "--index",
                    str(index_csv),
                    "--images-root",
                    str(dataset_root / "images"),
                    "--out",
                    str(out_dir),
                    "--seed",
                    "0",
                    "--max-over-majority-delta",
                    "0.01",
                ]
            )
            self.assertEqual(rc, 0, msg=out)

            summary_csv = out_dir / "probe_results_summary.csv"
            self.assertTrue(summary_csv.exists())

            dep_summary_csv = out_dir / "env_dependency_metrics_summary.csv"
            self.assertTrue(dep_summary_csv.exists())

            grids = sorted((expected_out_dir / "grids").glob("cluster_*.png"))
            self.assertGreaterEqual(len(grids), 3)

            probe_csv = expected_out_dir / "probe_results.csv"
            report_json = expected_out_dir / "diagnostics.json"
            self.assertTrue(probe_csv.exists())
            self.assertTrue(report_json.exists())

            report = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertIn("probe", report)
            self.assertIn("obj", report["probe"])
            self.assertIn("attr", report["probe"])
            self.assertIn("accuracy", report["probe"]["obj"])
            self.assertIn("majority_accuracy", report["probe"]["obj"])

            self.assertIn("env_dependency_metrics", report)

            # With leaky construction, should flag at least obj.
            self.assertTrue(report["flagged"])
            self.assertTrue((expected_out_dir / "FLAGGED").exists())
