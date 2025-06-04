import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import torch

    from CausalCZSL.features.cache import CacheSpec, write_cache
    from CausalCZSL.features.index import file_sha256, load_mit_states_index
    from CausalCZSL.models.grl import grad_reverse
    from CausalCZSL.splits.split_csv import SplitSpec, assign_splits, write_split_csv
    from CausalCZSL.train.dataset import TrainingDataset
    from CausalCZSL.train.train_czsl import train_baseline_czsl
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    CacheSpec = None  # type: ignore[assignment]
    write_cache = None  # type: ignore[assignment]
    file_sha256 = None  # type: ignore[assignment]
    load_mit_states_index = None  # type: ignore[assignment]
    grad_reverse = None  # type: ignore[assignment]
    SplitSpec = None  # type: ignore[assignment]
    assign_splits = None  # type: ignore[assignment]
    write_split_csv = None  # type: ignore[assignment]
    TrainingDataset = None  # type: ignore[assignment]
    train_baseline_czsl = None  # type: ignore[assignment]

def _write_fake_index(path: Path, *, attr_ids: np.ndarray, obj_ids: np.ndarray, pair_ids: np.ndarray) -> None:
    n = int(pair_ids.shape[0])
    lines = ["sample_id,image_path,attr,obj,attr_id,obj_id,pair,pair_id\n"]
    for i in range(n):
        a = int(attr_ids[i])
        o = int(obj_ids[i])
        p = int(pair_ids[i])
        lines.append(f"{i},x/{i}.jpg,a{a},o{o},{a},{o},a{a}::o{o},{p}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _write_env_csv(path: Path, *, env_ids: np.ndarray) -> None:
    n = int(env_ids.shape[0])
    lines = ["sample_id,env_cluster\n"]
    for i in range(n):
        lines.append(f"{i},{int(env_ids[i])}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _make_training_dataset(
    td_path: Path,
    *,
    embeddings: np.ndarray,
    attr_ids: np.ndarray,
    obj_ids: np.ndarray,
    pair_ids: np.ndarray,
    env_ids: np.ndarray,
) -> TrainingDataset:
    index_csv = td_path / "mit_states_index.csv"
    cache_dir = td_path / "cache"
    split_csv = td_path / "splits.csv"
    env_csv = td_path / "env.csv"

    _write_fake_index(index_csv, attr_ids=attr_ids, obj_ids=obj_ids, pair_ids=pair_ids)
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

    rows = load_mit_states_index(index_csv)
    splits, _ = assign_splits(rows, SplitSpec(strategy="by_pair", seed=0, val_frac=0.1, test_frac=0.1))
    write_split_csv(split_csv, rows, splits, key_column="pair")

    _write_env_csv(env_csv, env_ids=env_ids)

    return TrainingDataset(
        index_csv=index_csv,
        cache_dir=cache_dir,
        split_file=split_csv,
        env_csv=env_csv,
        normalize_image_embeddings=False,
    )


class TestGRLAdversary(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

    def test_grad_reverse_scales_and_flips(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = grad_reverse(x, gamma=2.0)
        y.sum().backward()
        self.assertTrue(torch.allclose(x.grad, torch.tensor([-2.0, -2.0, -2.0])))

    def test_adv_reduces_env_probe_accuracy_vs_no_grl(self) -> None:
        rng = np.random.default_rng(0)
        n_attrs, n_objs = 4, 4
        n_pairs = n_attrs * n_objs
        d = 8
        d_task = d - 1

        pair_attr = np.repeat(np.arange(n_attrs, dtype=np.int64), n_objs)
        pair_obj = np.tile(np.arange(n_objs, dtype=np.int64), n_attrs)

        prototypes = rng.standard_normal((n_pairs, d_task)).astype(np.float32)
        prototypes = prototypes / np.linalg.norm(prototypes, axis=1, keepdims=True).clip(1e-12, None)

        n = 1200
        y_pair = rng.integers(0, n_pairs, size=(n,), dtype=np.int64)
        env = rng.integers(0, 2, size=(n,), dtype=np.int64)

        x_task = prototypes[y_pair] + 0.05 * rng.standard_normal((n, d_task)).astype(np.float32)
        env_signal = ((env * 2 - 1).astype(np.float32) * 3.0).reshape(n, 1)
        x = np.concatenate([x_task, env_signal], axis=1).astype(np.float32, copy=False)

        def run(*, gamma_max: float) -> float:
            with tempfile.TemporaryDirectory() as td:
                ds = _make_training_dataset(
                    Path(td),
                    embeddings=x,
                    attr_ids=pair_attr[y_pair],
                    obj_ids=pair_obj[y_pair],
                    pair_ids=y_pair,
                    env_ids=env,
                )
                cfg = {
                    "seed": 0,
                    "device": "cpu",
                    "epochs": 5,
                    "batch_size": 128,
                    "lr": 0.2,
                    "weight_decay": 0.0,
                    "temperature": 0.2,
                    "patience": 0,
                    "normalize_pair_embeddings": True,
                    "enable_env_probe": True,
                    "gamma_adv_max": float(gamma_max),
                    "gamma_adv_warmup_epochs": 0,
                    "gamma_adv_ramp_epochs": 1,
                    "image_adapter": "linear",
                }
                out = train_baseline_czsl(dataset=ds, config=cfg, run_dir=Path(td) / "run")
            return float(out["history"][-1]["env_adv_acc"])

        acc_no_grl = run(gamma_max=0.0)
        acc_grl = run(gamma_max=1.0)

        # Baseline sanity: env is trivially encoded in the last dimension, so probe should be strong.
        self.assertGreater(acc_no_grl, 0.80)
        # With GRL, the learnable adapter should learn to remove env signal, reducing env accuracy.
        self.assertLess(acc_grl, acc_no_grl - 0.20)
        self.assertLess(acc_grl, 0.75)


if __name__ == "__main__":
    unittest.main()
