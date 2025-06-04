from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from CausalCZSL.features.index import MitStatesIndexRow
from CausalCZSL.splits.split_data import Split
from CausalCZSL.train.train_utils import _compact_pairs, load_mit_states_training_arrays, load_split_dataclass

IndexLike = Union[torch.Tensor, np.ndarray, Sequence[int], slice]

def _load_env_ids_csv(env_csv: Path) -> dict[int, int]:
    env_csv = Path(env_csv)
    if not env_csv.exists():
        raise FileNotFoundError(f"env_csv does not exist: {env_csv}")

    sid_to_env: dict[int, int] = {}
    with env_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "sample_id" not in reader.fieldnames or "env_cluster" not in reader.fieldnames:
            raise ValueError(f"Invalid env_csv headers (need sample_id,env_cluster): {env_csv}")
        for row in reader:
            sid_to_env[int(row["sample_id"])] = int(row["env_cluster"])
    return sid_to_env


@dataclass(frozen=True)
class TrainingBatch:
    idx: torch.Tensor
    x: torch.Tensor
    attr_id: torch.Tensor
    obj_id: torch.Tensor
    pair_id: torch.Tensor
    env_id: Optional[torch.Tensor] = None

    def to(self, device: Union[str, torch.device]) -> TrainingBatch:
        dev = torch.device(device)
        return TrainingBatch(
            idx=self.idx.to(device=dev),
            x=self.x.to(device=dev),
            attr_id=self.attr_id.to(device=dev),
            obj_id=self.obj_id.to(device=dev),
            pair_id=self.pair_id.to(device=dev),
            env_id=self.env_id.to(device=dev) if self.env_id is not None else None,
        )


@dataclass
class TrainingDataset(Dataset[TrainingBatch]):
    """Loads and holds per-sample tensors for training/eval.

    Inputs are only paths; tensors are materialized during initialization.
    """

    index_csv: Path
    cache_dir: Path
    split_file: Path
    env_csv: Optional[Path] = None
    mapping: Optional[Mapping[str, int]] = None
    normalize_image_embeddings: bool = False

    rows: list[MitStatesIndexRow] = field(init=False, repr=False)
    split: Split = field(init=False, repr=False)

    embeddings: torch.Tensor = field(init=False)  # [N,D]
    attr_ids: torch.Tensor = field(init=False)  # [N]
    obj_ids: torch.Tensor = field(init=False)  # [N]
    pair_ids_raw: torch.Tensor = field(init=False)  # [N] 

    n_attributes: int = field(init=False)
    n_objects: int = field(init=False)

    pair_attr_ids: torch.Tensor = field(init=False)  # [P]
    pair_obj_ids: torch.Tensor = field(init=False)  # [P]
    pair_ids: torch.Tensor = field(init=False)  # [N]

    split_ids: torch.Tensor = field(init=False)  # [N] (train=0,val=1,test=2 by default mapping)
    sample_ids: torch.Tensor = field(init=False)  # [N]
    env_ids: Optional[torch.Tensor] = field(init=False, default=None)  # [N]

    meta: Dict[str, Any] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.index_csv = Path(self.index_csv)
        self.cache_dir = Path(self.cache_dir)
        self.split_file = Path(self.split_file)
        self.env_csv = Path(self.env_csv) if self.env_csv is not None else None

        rows, embeddings_full, cache_meta = load_mit_states_training_arrays(index_csv=self.index_csv, cache_dir=self.cache_dir)
        self.rows = rows
        self.sample_ids = torch.as_tensor([int(r.sample_id) for r in rows], dtype=torch.long)

        self.embeddings = torch.as_tensor(embeddings_full, dtype=torch.float32)
        if bool(self.normalize_image_embeddings):
            self.embeddings = F.normalize(self.embeddings, dim=1, eps=1e-12)

        self.attr_ids = torch.as_tensor([int(r.attr_id) for r in rows], dtype=torch.long)
        self.obj_ids = torch.as_tensor([int(r.obj_id) for r in rows], dtype=torch.long)
        self.pair_ids_raw = torch.as_tensor([int(r.pair_id) for r in rows], dtype=torch.long)
        self.n_attributes = int(torch.unique(self.attr_ids).numel())
        self.n_objects = int(torch.unique(self.obj_ids).numel())

        self.pair_ids, self.pair_attr_ids, self.pair_obj_ids, _ = _compact_pairs(
            pair_ids=self.pair_ids_raw,
            attr_ids=self.attr_ids,
            obj_ids=self.obj_ids,
        )

        split = load_split_dataclass(split_path=self.split_file, rows=rows)
        self.split = split

        if self.mapping is None:
            self.mapping = {"train": 0, "val": 1, "test": 2, "id_test": 3, "ood_test": 4, "dropped": -1}

        split_ids = torch.as_tensor(split.to_ids(self.mapping, on_unknown="error", default=-1), dtype=torch.long)
        self.split_ids = split_ids

        env_meta: Dict[str, Any] = {}
        if self.env_csv is not None:
            sid_to_env = _load_env_ids_csv(self.env_csv)
            env_list: list[int] = []
            missing = 0
            for r in rows:
                sid = int(r.sample_id)
                if sid not in sid_to_env:
                    missing += 1
                    env_list.append(-1)
                else:
                    env_list.append(int(sid_to_env[sid]))
            if missing:
                raise ValueError(f"env_csv missing {missing} sample_id entries: {self.env_csv}")
            self.env_ids = torch.as_tensor(np.asarray(env_list, dtype=np.int64), dtype=torch.long, device=self.embeddings.device)
            env_meta = {
                "path": str(self.env_csv),
                "n_envs": int(np.unique(np.asarray(env_list, dtype=np.int64)).size),
            }

        self.meta = {
            "cache": dict(cache_meta),
            "split": dict(split.meta),
            "env": env_meta,
            "normalized_image_embeddings": bool(self.normalize_image_embeddings),
        }

        self._validate_shapes()

    def _validate_shapes(self) -> None:
        if self.embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D [N,D], got shape {tuple(self.embeddings.shape)}")
        n = int(self.embeddings.shape[0])
        for name, t in [
            ("attr_ids", self.attr_ids),
            ("obj_ids", self.obj_ids),
            ("pair_ids", self.pair_ids),
            ("split_ids", self.split_ids),
            ("sample_ids", self.sample_ids),
        ]:
            if int(t.numel()) != n:
                raise ValueError(f"{name} must have length N={n}, got {int(t.numel())}")
        if self.env_ids is not None and int(self.env_ids.numel()) != n:
            raise ValueError(f"env_ids must have length N={n}, got {int(self.env_ids.numel())}")

    @property
    def n(self) -> int:
        return int(self.embeddings.shape[0])

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def n_pairs(self) -> int:
        return int(self.pair_attr_ids.shape[0])

    @property
    def is_bias_split(self) -> bool:
        return self.split.is_bias_split
    
    def __len__(self) -> int:  # type: ignore[override]
        return self.n

    def __getitem__(self, i: int) -> TrainingBatch:  # type: ignore[override]
        j = int(i)
        return TrainingBatch(
            idx=torch.as_tensor(j, dtype=torch.long),
            x=self.embeddings[j],
            attr_id=self.attr_ids[j],
            obj_id=self.obj_ids[j],
            pair_id=self.pair_ids[j],
            env_id=self.env_ids[j] if self.env_ids is not None else None,
        )

    def take(self, idx: IndexLike) -> TrainingDataset:
        if isinstance(idx, slice):
            start, stop, step = idx.indices(self.n)
            idx_cpu = torch.arange(start, stop, step, dtype=torch.long, device="cpu")
        elif isinstance(idx, torch.Tensor):
            idx_raw = idx.detach()
            if idx_raw.dtype == torch.bool:
                idx_flat = idx_raw.reshape(-1)
                if int(idx_flat.numel()) != self.n:
                    raise ValueError(
                        f"Boolean mask must have length N={self.n}, got {int(idx_flat.numel())}"
                    )
                idx_cpu = torch.nonzero(idx_flat, as_tuple=False).reshape(-1).to(device="cpu", dtype=torch.long)
            else:
                idx_cpu = idx_raw.to(device="cpu", dtype=torch.long).reshape(-1)
        else:
            arr = np.asarray(idx)
            if arr.dtype == np.bool_:
                arr = arr.reshape(-1)
                if int(arr.size) != self.n:
                    raise ValueError(f"Boolean mask must have length N={self.n}, got {int(arr.size)}")
                idx_cpu = torch.from_numpy(np.nonzero(arr)[0].astype(np.int64, copy=False))
            else:
                idx_cpu = torch.from_numpy(np.asarray(arr, dtype=np.int64).reshape(-1))

        if int(idx_cpu.numel()) > 0:
            n = self.n
            idx_norm = idx_cpu.clone()
            neg = idx_norm < 0
            if bool(neg.any()):
                idx_norm[neg] += n
            oob = (idx_norm < 0) | (idx_norm >= n)
            if bool(oob.any()):
                bad = idx_cpu[torch.nonzero(oob, as_tuple=False)[0].item()].item()
                raise IndexError(f"Index {int(bad)} is out of bounds for dataset of length {n}")
            idx_cpu = idx_norm

        idx_t = idx_cpu.to(device=self.embeddings.device, dtype=torch.long)

        ds = object.__new__(TrainingDataset)
        ds.index_csv = Path(self.index_csv)
        ds.cache_dir = Path(self.cache_dir)
        ds.split_file = Path(self.split_file)
        ds.env_csv = Path(self.env_csv) if self.env_csv is not None else None
        ds.mapping = dict(self.mapping) if self.mapping is not None else None
        ds.normalize_image_embeddings = bool(self.normalize_image_embeddings)
        idx_list = idx_cpu.tolist()
        idx_np = idx_cpu.numpy()
        ds.rows = [self.rows[int(i)] for i in idx_list]
        ds.split = Split(
            labels=np.asarray(self.split.labels, dtype=object).reshape(-1)[idx_np],
            sample_ids=np.asarray(self.split.sample_ids, dtype=np.int64).reshape(-1)[idx_np],
            format=self.split.format,
            source_path=self.split.source_path,
            meta=dict(self.split.meta),
        )

        ds.n_attributes = self.n_attributes
        ds.n_objects = self.n_objects
        ds.pair_attr_ids = self.pair_attr_ids
        ds.pair_obj_ids = self.pair_obj_ids

        ds.embeddings = self.embeddings.index_select(0, idx_t)
        ds.attr_ids = self.attr_ids.index_select(0, idx_t)
        ds.obj_ids = self.obj_ids.index_select(0, idx_t)
        ds.pair_ids = self.pair_ids.index_select(0, idx_t)
        ds.pair_ids_raw = self.pair_ids_raw.index_select(0, idx_t)
        ds.split_ids = self.split_ids.index_select(0, idx_t)
        ds.sample_ids = self.sample_ids.index_select(0, idx_t)
        ds.env_ids = self.env_ids.index_select(0, idx_t) if self.env_ids is not None else None
        ds.meta = dict(self.meta)

        ds._validate_shapes()
        return ds

    def split_mask(self, split: str, *, mapping: Optional[Mapping[str, int]] = None) -> torch.Tensor:
        split_ids = self.split_ids
        split_id = self.mapping[split]
        if mapping is not None:
            split_ids = torch.as_tensor(self.split.to_ids(mapping, on_unknown="error", default=-1), dtype=torch.long)
            split_id = mapping[split]

        return split_ids == split_id

    def split_indices(self, split: str, *, mapping: Optional[Mapping[str, int]] = None) -> torch.Tensor:
        mask = self.split_mask(split, mapping=mapping)
        return torch.nonzero(mask, as_tuple=False).reshape(-1)
