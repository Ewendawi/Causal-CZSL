import tempfile
import unittest
from pathlib import Path

from scripts import splits as splits_mod


def _write_min_index_csv(path: Path, *, n: int = 20) -> None:
    lines = ["sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n"]
    for sid in range(int(n)):
        a_id = sid % 3
        o_id = (sid // 3) % 3
        pair_id = a_id * 3 + o_id
        rel = f"a{a_id}_o{o_id}/{sid}.jpg"
        lines.append(f"{sid},{rel},a{a_id},o{o_id},{a_id},{o_id},a{a_id}::o{o_id},{pair_id}\n")
    path.write_text("".join(lines), encoding="utf-8")


class TestSplitsRunCsvConfig(unittest.TestCase):
    def test_run_csv_from_flat_yaml_config(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "index.csv"
            out_csv = td_path / "splits.csv"
            cfg = td_path / "job.yaml"
            _write_min_index_csv(index_csv, n=30)

            cfg.write_text(
                "\n".join(
                    [
                        "command: csv",
                        "dataset: mit_states",
                        f"index: {index_csv.name}",
                        f"out: {out_csv.name}",
                        "seed: 0",
                        "strategy: by_pair",
                        "val_frac: 0.20",
                        "test_frac: 0.10",
                        "with_key: pair",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            rc = int(splits_mod.main(["--config", str(cfg)]))
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.exists())
            self.assertTrue(out_csv.with_suffix(".meta.json").exists())


if __name__ == "__main__":
    unittest.main()
