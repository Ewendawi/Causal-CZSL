from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import DataLoader 

from CausalCZSL.train.dataset import TrainingBatch, TrainingDataset

def _collate_batch(items: list[TrainingBatch]) -> TrainingBatch:
    if not items:
        raise ValueError("Cannot collate an empty batch")

    if items[0].env_id is not None:
        env_id = torch.stack([b.env_id for b in items], dim=0)
    else:
        env_id = None
    
    return TrainingBatch(
        idx=torch.stack([b.idx for b in items], dim=0),
        x=torch.stack([b.x for b in items], dim=0),
        attr_id=torch.stack([b.attr_id for b in items], dim=0),
        obj_id=torch.stack([b.obj_id for b in items], dim=0),
        pair_id=torch.stack([b.pair_id for b in items], dim=0),
        env_id=env_id,
    )


def indices_for_labels(labels: Sequence[object], include: Union[str, Sequence[str]]) -> np.ndarray:
    """Return indices whose label is in `include`."""
    if isinstance(include, str):
        include_set = {include}
    else:
        include_set = {str(x) for x in include}
    lab = np.asarray(labels, dtype=object).reshape(-1)
    mask = np.isin(lab, np.asarray(sorted(include_set), dtype=object))
    return np.flatnonzero(mask).astype(np.int64, copy=False)


def indices_for_split(
    ds: TrainingDataset,
    split: str,
    *,
    mapping: Optional[dict[str, int]] = None,
) -> torch.Tensor:
    """Return dataset indices belonging to `split`."""
    return ds.split_indices(str(split), mapping=mapping)


def build_dataloader(
    ds: TrainingDataset,
    *,
    split: Optional[str] = None,
    mapping: Optional[dict[str, int]] = None,
    batch_size: int = 256,
    shuffle: bool = True,
    seed: int = 0,
    drop_last: bool = False,
) -> Optional[DataLoader[TrainingBatch]]:
    """Build a torch DataLoader from a TrainingDataset, filtered split."""
    if int(batch_size) <= 0:
        return None

    elif split is not None:
        idx = ds.split_indices(split, mapping=mapping)
    else:
        idx = torch.arange(ds.n, dtype=torch.long, device=ds.embeddings.device)

    if int(idx.numel()) == 0:
        return None

    gen = torch.Generator()
    gen.manual_seed(int(seed))

    idx_list = idx.detach().to(device="cpu", dtype=torch.long).tolist()
    torch_ds = ds.take(idx_list)
    return DataLoader(
        torch_ds,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(drop_last),
        generator=gen,
        collate_fn=_collate_batch,
    )
