import unittest

import tempfile
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    from CausalCZSL.features.cache import CacheSpec, write_cache
    from CausalCZSL.features.index import file_sha256, load_mit_states_index
    from CausalCZSL.splits.split_csv import SplitSpec, assign_splits, write_split_csv
    from CausalCZSL.train.losses import invariance_from_per_sample_losses, invariance_penalty
    from CausalCZSL.train.dataset import TrainingDataset
    from CausalCZSL.train.train_czsl import train_baseline_czsl
except ModuleNotFoundError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    CacheSpec = None  # type: ignore[assignment]
    write_cache = None  # type: ignore[assignment]
    file_sha256 = None  # type: ignore[assignment]
    load_mit_states_index = None  # type: ignore[assignment]
    SplitSpec = None  # type: ignore[assignment]
    assign_splits = None  # type: ignore[assignment]
    write_split_csv = None  # type: ignore[assignment]
    invariance_from_per_sample_losses = None  # type: ignore[assignment]
    invariance_penalty = None  # type: ignore[assignment]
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
) -> tuple[TrainingDataset, dict[str, str]]:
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

    ds = TrainingDataset(
        index_csv=index_csv,
        cache_dir=cache_dir,
        split_file=split_csv,
        env_csv=env_csv,
        normalize_image_embeddings=False,
    )
    return ds, {"index_csv": str(index_csv), "cache_dir": str(cache_dir), "split_file": str(split_csv), "env_csv": str(env_csv)}


class TestInvariancePenalty(unittest.TestCase):
    def setUp(self) -> None:
        if torch is None:
            self.skipTest("torch is not installed")

    def test_penalty_zero_when_group_losses_equal(self) -> None:
        group_means = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        p_var = invariance_penalty(group_means, method="group_var")
        p_dro = invariance_penalty(group_means, method="group_dro")
        self.assertAlmostEqual(float(p_var.item()), 0.0, places=7)
        self.assertAlmostEqual(float(p_dro.item()), 0.0, places=7)

    def test_enabling_invariance_changes_gradients(self) -> None:
        logits0 = torch.tensor([[3.0, 0.0], [0.0, 3.0], [0.0, 3.0], [0.0, 3.0]], requires_grad=True)
        y = torch.tensor([0, 1, 1, 1], dtype=torch.long)
        env = torch.tensor([0, 0, 1, 1], dtype=torch.long)

        loss0 = F.cross_entropy(logits0, y)
        loss0.backward()
        g0 = logits0.grad.detach().clone()

        logits1 = logits0.detach().clone().requires_grad_(True)
        per = F.cross_entropy(logits1, y, reduction="none")
        stats = invariance_from_per_sample_losses(per, env, method="group_var")
        loss1 = torch.mean(per) + 0.5 * stats.penalty
        loss1.backward()
        g1 = logits1.grad.detach().clone()

        self.assertFalse(torch.allclose(g0, g1))

    def test_train_with_invariance_is_stable_and_logs_group_losses(self) -> None:
        rng = np.random.default_rng(0)
        n_attrs, n_objs, d = 6, 6, 16
        pair_attr = np.repeat(np.arange(n_attrs, dtype=np.int64), n_objs)
        pair_obj = np.tile(np.arange(n_objs, dtype=np.int64), n_attrs)

        gt_attr = rng.standard_normal((n_attrs, d)).astype(np.float32)
        gt_obj = rng.standard_normal((n_objs, d)).astype(np.float32)
        gt_pairs = gt_attr[pair_attr] + gt_obj[pair_obj]
        gt_pairs = gt_pairs / np.linalg.norm(gt_pairs, axis=1, keepdims=True).clip(1e-12, None)

        n = 1000
        y_pair = rng.integers(0, n_attrs * n_objs, size=(n,), dtype=np.int64)
        x = gt_pairs[y_pair] + 0.05 * rng.standard_normal((n, d)).astype(np.float32)
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12, None)

        attr_ids = pair_attr[y_pair]
        obj_ids = pair_obj[y_pair]

        # Two env groups with a mild skew to make group losses differ.
        env_ids = (rng.random(size=(n,)) > 0.7).astype(np.int64)

        with tempfile.TemporaryDirectory() as td:
            ds, _paths = _make_training_dataset(
                Path(td),
                embeddings=x,
                attr_ids=attr_ids,
                obj_ids=obj_ids,
                pair_ids=y_pair,
                env_ids=env_ids,
            )
            cfg = {
                "seed": 0,
                "device": "cpu",
                "epochs": 2,
                "batch_size": 128,
                "lr": 0.2,
                "weight_decay": 0.0,
                "temperature": 0.2,
                "patience": 0,
                "normalize_pair_embeddings": True,
                "lambda_inv": 0.25,
                "inv_method": "group_var",
            }
            metrics = train_baseline_czsl(dataset=ds, config=cfg, run_dir=Path(td) / "run")

        self.assertTrue(np.isfinite(float(metrics["train"]["loss"])))
        history = metrics["history"]
        self.assertGreaterEqual(len(history), 1)
        self.assertIn("inv_penalty", history[0])
        self.assertTrue(np.isfinite(float(history[0]["inv_penalty"])))


if __name__ == "__main__":
    unittest.main()
