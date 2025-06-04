import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts import splits as splits_mod


def _write_index_and_env(
    *,
    index_csv: Path,
    env_csv: Path,
    samples: list[tuple[int, int, int]],
    n_attrs: int,
    n_objs: int,
) -> None:
    """
    samples: list of (pair_id, env_cluster, count) entries.
    """
    # Map pair_id -> (attr_id, obj_id) deterministically.
    def pair_to_attr_obj(pair_id: int) -> tuple[int, int]:
        a = int(pair_id) // int(n_objs)
        o = int(pair_id) % int(n_objs)
        if a >= int(n_attrs):
            raise ValueError("pair_id too large for n_attrs/n_objs")
        return a, o

    index_lines = ["sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n"]
    env_lines = ["sample_id,env_cluster\n"]
    sid = 0
    for pair_id, env_cluster, count in samples:
        a_id, o_id = pair_to_attr_obj(int(pair_id))
        for j in range(int(count)):
            rel = f"a{a_id}_o{o_id}/{sid}_{j}.jpg"
            index_lines.append(
                f"{sid},{rel},a{a_id},o{o_id},{a_id},{o_id},a{a_id}::o{o_id},{pair_id}\n"
            )
            env_lines.append(f"{sid},{env_cluster}\n")
            sid += 1

    index_csv.write_text("".join(index_lines), encoding="utf-8")
    env_csv.write_text("".join(env_lines), encoding="utf-8")


class TestMakeSplits(unittest.TestCase):
    def _run_job_config(self, config_path: Path) -> tuple[int, str]:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            try:
                rc = int(splits_mod.main(["--config", str(config_path)]))
            except SystemExit as e:
                if isinstance(e.code, int) or e.code is None:
                    rc = int(e.code or 0)
                else:
                    rc = 1
                    buf_err.write(str(e.code))
                    if not str(e.code).endswith("\n"):
                        buf_err.write("\n")
        return rc, buf_out.getvalue() + buf_err.getvalue()

    def test_make_splits_disjoint_deterministic_and_writes_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "index.csv"
            env_csv = td_path / "env_ids.csv"
            out_dir_1 = td_path / "out1"
            out_dir_2 = td_path / "out2"

            # Pair 0: env0 dominant, env1 OOD
            # Pair 1: env0 dominant, env2 OOD
            # Pair 2: single env only (no OOD), but can still contribute to train.
            _write_index_and_env(
                index_csv=index_csv,
                env_csv=env_csv,
                samples=[
                    (0, 0, 10),
                    (0, 1, 5),
                    (1, 0, 8),
                    (1, 2, 5),
                    (2, 3, 12),
                ],
                n_attrs=3,
                n_objs=3,
            )

            cfg = td_path / "cfg.yaml"
            cfg.write_text(
                "\n".join(
                    [
                        "min_train_per_pair: 5",
                        "min_ood_per_pair: 5",
                        "max_train_envs: 1",
                        "val_frac: 0.20",
                        "id_test_frac: 0.10",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            job_cfg_1 = td_path / "job1.yaml"
            job_cfg_1.write_text(
                "\n".join(
                    [
                        "command: bias",
                        f"env: {env_csv.name}",
                        f"index: {index_csv.name}",
                        f"out: {out_dir_1.name}",
                        "seed: 0",
                        f"split_config: {cfg.name}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            rc1, out1 = self._run_job_config(job_cfg_1)
            self.assertEqual(rc1, 0, msg=out1)

            job_cfg_2 = td_path / "job2.yaml"
            job_cfg_2.write_text(
                "\n".join(
                    [
                        "command: bias",
                        f"env: {env_csv.name}",
                        f"index: {index_csv.name}",
                        f"out: {out_dir_2.name}",
                        "seed: 0",
                        f"split_config: {cfg.name}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            rc2, out2 = self._run_job_config(job_cfg_2)
            self.assertEqual(rc2, 0, msg=out2)

            split1 = out_dir_1 / "bias_split_seed0.json"
            split2 = out_dir_2 / "bias_split_seed0.json"
            self.assertTrue(split1.exists())
            self.assertTrue(split2.exists())

            # AC3: deterministic output for fixed seed.
            self.assertEqual(split1.read_bytes(), split2.read_bytes())

            # AC4: stats + per-pair CSV are saved.
            self.assertTrue((out_dir_1 / "bias_split_stats_seed0.json").exists())
            self.assertTrue((out_dir_1 / "bias_split_pair_stats_seed0.csv").exists())

            # Same run via a single job config (flat YAML; works without PyYAML).
            out_dir_3 = td_path / "out3"
            job_cfg = td_path / "job.yaml"
            job_cfg.write_text(
                "\n".join(
                    [
                        "command: bias",
                        f"env: {env_csv.name}",
                        f"index: {index_csv.name}",
                        f"out: {out_dir_3.name}",
                        "seed: 0",
                        "min_train_per_pair: 5",
                        "min_ood_per_pair: 5",
                        "max_train_envs: 1",
                        "val_frac: 0.20",
                        "id_test_frac: 0.10",
                        "fail_on_problematic_pairs: false",
                        "require_ood_pairs: true",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            rc3, out3 = self._run_job_config(job_cfg)
            self.assertEqual(rc3, 0, msg=out3)
            self.assertTrue((out_dir_3 / "bias_split_seed0.json").exists(), msg=out3)

            # AC1/AC2: disjoint envs and min counts for pairs that have OOD.
            obj = json.loads(split1.read_text(encoding="utf-8"))
            splits = {int(k): str(v) for k, v in obj["splits"].items()}

            # Reconstruct pair/env from synthetic index/env files (simple CSV parsing).
            sid_to_pair: dict[int, int] = {}
            for line in index_csv.read_text(encoding="utf-8").splitlines()[1:]:
                sid_s, _, _, _, _, _, _, pair_id_s = line.split(",")
                sid_to_pair[int(sid_s)] = int(pair_id_s)
            sid_to_env: dict[int, int] = {}
            for line in env_csv.read_text(encoding="utf-8").splitlines()[1:]:
                sid_s, env_s = line.split(",")
                sid_to_env[int(sid_s)] = int(env_s)

            pairs_with_ood = sorted({sid_to_pair[sid] for sid, s in splits.items() if s == "ood_test"})
            self.assertGreaterEqual(len(pairs_with_ood), 2)
            for pid in pairs_with_ood:
                train_envs = {sid_to_env[sid] for sid, s in splits.items() if s == "train" and sid_to_pair[sid] == pid}
                ood_envs = {sid_to_env[sid] for sid, s in splits.items() if s == "ood_test" and sid_to_pair[sid] == pid}
                self.assertTrue(train_envs.isdisjoint(ood_envs))

                n_train = sum(1 for sid, s in splits.items() if s == "train" and sid_to_pair[sid] == pid)
                n_ood = sum(1 for sid, s in splits.items() if s == "ood_test" and sid_to_pair[sid] == pid)
                self.assertGreaterEqual(n_train, 5)
                self.assertGreaterEqual(n_ood, 5)

    def test_make_splits_fails_with_diagnostics_when_constraints_impossible(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            index_csv = td_path / "index.csv"
            env_csv = td_path / "env_ids.csv"
            out_dir = td_path / "out"

            # Pair 0 has two envs but too few total to satisfy min_train=5 and min_ood=5.
            _write_index_and_env(
                index_csv=index_csv,
                env_csv=env_csv,
                samples=[
                    (0, 0, 4),
                    (0, 1, 4),
                ],
                n_attrs=2,
                n_objs=2,
            )

            cfg = td_path / "cfg.yaml"
            cfg.write_text(
                "\n".join(
                    [
                        "min_train_per_pair: 5",
                        "min_ood_per_pair: 5",
                        "max_train_envs: 1",
                        "val_frac: 0.10",
                        "id_test_frac: 0.10",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            job_cfg = td_path / "job_fail.yaml"
            job_cfg.write_text(
                "\n".join(
                    [
                        "command: bias",
                        f"env: {env_csv.name}",
                        f"index: {index_csv.name}",
                        f"out: {out_dir.name}",
                        "seed: 0",
                        f"split_config: {cfg.name}",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            rc, out = self._run_job_config(job_cfg)
            self.assertNotEqual(rc, 0)
            self.assertIn("no pairs could be assigned to ood_test", out.lower())
            self.assertIn("pair_id", out.lower())


if __name__ == "__main__":
    unittest.main()
