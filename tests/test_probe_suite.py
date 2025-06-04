import importlib.util
import unittest

import numpy as np

from CausalCZSL.eval.probes import run_probe_suite


class TestProbeSuite(unittest.TestCase):
    def setUp(self) -> None:
        if importlib.util.find_spec("sklearn") is None:
            self.skipTest("scikit-learn is not installed")

    def test_probe_suite_is_deterministic(self) -> None:
        rng = np.random.default_rng(0)
        n = 500
        d = 12
        env = rng.integers(0, 3, size=(n,), dtype=np.int64)
        obj = (env + rng.integers(0, 2, size=(n,), dtype=np.int64)) % 5
        attr = (2 * env + rng.integers(0, 2, size=(n,), dtype=np.int64)) % 7

        rep = rng.standard_normal((n, d)).astype(np.float32)
        rep[:, 0] += env.astype(np.float32) * 2.0  # make env predictable from rep

        out1 = run_probe_suite(rep=rep, env_ids=env, obj_ids=obj, attr_ids=attr, seed=123, val_frac=0.2)
        out2 = run_probe_suite(rep=rep, env_ids=env, obj_ids=obj, attr_ids=attr, seed=123, val_frac=0.2)
        self.assertEqual(out1, out2)
        self.assertIn("env_from_rep", out1)
        self.assertIn("obj_from_env", out1)
        self.assertIn("attr_from_env", out1)

        # sanity: env should be well above majority
        env_acc = float(out1["env_from_rep"]["accuracy"])
        env_maj = float(out1["env_from_rep"]["majority_accuracy"])
        self.assertGreater(env_acc, env_maj + 0.1)


if __name__ == "__main__":
    unittest.main()

