from pathlib import Path

import numpy as np
import pytest
import torch

from CausalCZSL.features.index import MitStatesIndexRow
from CausalCZSL.splits.split_data import Split
from CausalCZSL.train.dataset import TrainingDataset


def _dummy_dataset(n: int = 5, d: int = 3) -> TrainingDataset:
    ds = object.__new__(TrainingDataset)
    ds.index_csv = Path("dummy_index.csv")
    ds.cache_dir = Path("dummy_cache")
    ds.split_file = Path("dummy_split.csv")
    ds.env_csv = None
    ds.mapping = {"train": 0, "val": 1, "test": 2, "id_test": 3, "ood_test": 4, "dropped": -1}
    ds.normalize_image_embeddings = False

    ds.rows = [
        MitStatesIndexRow(
            sample_id=i,
            image_path=f"img_{i}.jpg",
            attr="a",
            obj="o",
            attr_id=i % 2,
            obj_id=i % 3,
            pair="a::o",
            pair_id=i % 3,
        )
        for i in range(n)
    ]
    labels = np.asarray(["train", "val", "train", "test", "val"][:n], dtype=object)
    sample_ids = np.arange(n, dtype=np.int64)
    ds.split = Split(labels=labels, sample_ids=sample_ids, format="split_csv", source_path="dummy", meta={})

    ds.embeddings = torch.arange(n * d, dtype=torch.float32).reshape(n, d)
    ds.attr_ids = torch.as_tensor([r.attr_id for r in ds.rows], dtype=torch.long)
    ds.obj_ids = torch.as_tensor([r.obj_id for r in ds.rows], dtype=torch.long)
    ds.pair_ids_raw = torch.as_tensor([r.pair_id for r in ds.rows], dtype=torch.long)

    ds.n_attributes = int(torch.unique(ds.attr_ids).numel())
    ds.n_objects = int(torch.unique(ds.obj_ids).numel())

    ds.pair_attr_ids = torch.as_tensor([0, 0, 1], dtype=torch.long)
    ds.pair_obj_ids = torch.as_tensor([0, 1, 0], dtype=torch.long)
    ds.pair_ids = ds.pair_ids_raw.clone()

    ds.split_ids = torch.as_tensor([ds.mapping[str(x)] for x in labels.tolist()], dtype=torch.long)
    ds.sample_ids = torch.as_tensor(sample_ids, dtype=torch.long)
    ds.env_ids = torch.as_tensor(np.arange(n, dtype=np.int64) % 2, dtype=torch.long)
    ds.meta = {}

    ds._validate_shapes()
    return ds


def test_take_indices_basic() -> None:
    ds = _dummy_dataset()
    out = ds.take([0, 2, 4])
    assert len(out) == 3
    assert torch.equal(out.embeddings, ds.embeddings.index_select(0, torch.as_tensor([0, 2, 4], dtype=torch.long)))
    assert [r.sample_id for r in out.rows] == [0, 2, 4]
    assert out.env_ids is not None
    assert torch.equal(out.env_ids, torch.as_tensor([0, 0, 0], dtype=torch.long))


def test_take_negative_indices_match_python() -> None:
    ds = _dummy_dataset()
    out = ds.take(torch.as_tensor([-1, 0], dtype=torch.long))
    assert [r.sample_id for r in out.rows] == [4, 0]
    assert torch.equal(out.embeddings[0], ds.embeddings[4])


def test_take_boolean_mask_torch_and_numpy() -> None:
    ds = _dummy_dataset()
    mask_t = torch.as_tensor([True, False, True, False, False])
    out_t = ds.take(mask_t)
    assert [r.sample_id for r in out_t.rows] == [0, 2]

    mask_np = np.asarray([True, False, True, False, False], dtype=bool)
    out_np = ds.take(mask_np)
    assert [r.sample_id for r in out_np.rows] == [0, 2]


def test_take_oob_raises() -> None:
    ds = _dummy_dataset()
    with pytest.raises(IndexError):
        ds.take([5])
    with pytest.raises(IndexError):
        ds.take([-6])
