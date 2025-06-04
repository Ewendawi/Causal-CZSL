import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from CausalCZSL.features.index import build_mit_states_index, load_mit_states_index


class TestMitStatesPrepare(unittest.TestCase):
    def _write_fake_dataset(self, root: Path) -> None:
        images = root / "images"
        (images / "old car").mkdir(parents=True, exist_ok=True)
        (images / "shiny car").mkdir(parents=True, exist_ok=True)
        (images / "old dog").mkdir(parents=True, exist_ok=True)

        for rel in [
            "old car/1.jpg",
            "old car/2.jpg",
            "shiny car/3.jpg",
            "old dog/4.jpg",
        ]:
            p = images / rel
            p.write_bytes(b"")  # file existence is enough for indexing

    def test_build_index_schema_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mit_states"
            root.mkdir(parents=True, exist_ok=True)
            self._write_fake_dataset(root)

            out1 = Path(td) / "out1.csv"
            out2 = Path(td) / "out2.csv"

            build_mit_states_index(root, out1, seed=0)
            build_mit_states_index(root, out2, seed=0)

            b1 = out1.read_bytes()
            b2 = out2.read_bytes()
            self.assertEqual(hashlib.sha256(b1).hexdigest(), hashlib.sha256(b2).hexdigest())
            self.assertEqual(b1, b2)

            rows = load_mit_states_index(out1)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0].sample_id, 0)
            self.assertTrue(all(r.image_path for r in rows))
            self.assertTrue(all(isinstance(r.attr_id, int) for r in rows))
            self.assertTrue(all(isinstance(r.obj_id, int) for r in rows))
            self.assertTrue(all(isinstance(r.pair_id, int) for r in rows))


if __name__ == "__main__":
    unittest.main()
