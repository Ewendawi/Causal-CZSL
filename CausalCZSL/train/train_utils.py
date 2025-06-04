from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from CausalCZSL.features.cache import CacheSpec, read_metadata, validate_cache
from CausalCZSL.features.index import MitStatesIndexRow, file_sha256, load_mit_states_index
from CausalCZSL.splits.split_csv import load_split_csv, load_split_csv_as_dict
from CausalCZSL.splits.stratified import select_stratified_indices
from CausalCZSL.splits.split_data import Split, SplitFormat, load_bias_split_json


class ResidualMLPAdapter(nn.Module):
    def __init__(
        self,
        *,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        device: torch.device,
    ) -> None:
        super().__init__()
        d = int(embedding_dim)
        h = int(hidden_dim)
        if d <= 0:
            raise ValueError("embedding_dim must be positive")
        if h <= 0:
            raise ValueError("hidden_dim must be positive")
        if float(dropout) < 0:
            raise ValueError("dropout must be >= 0")

        self.fc1 = nn.Linear(d, h, bias=True)
        self.act = nn.GELU()
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) else nn.Identity()
        self.fc2 = nn.Linear(h, d, bias=True)

        self.to(device=device, dtype=torch.float32)

        # Initialize as (near) identity via residual: y = x + f(x), and start with f(x)=0.
        with torch.no_grad():
            self.fc1.weight.zero_()
            self.fc1.bias.zero_()
            self.fc2.weight.zero_()
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.drop(self.act(self.fc1(x))))


def init_image_adapter(
    *,
    image_adapter: str,
    embedding_dim: int,
    device: torch.device,
    hidden_dim: int = 0,
    dropout: float = 0.0,
) -> nn.Module | None:
    """Initialize an optional image embedding adapter module.

    Supported:
      - "none": returns None
      - "linear": returns nn.Linear(D->D, bias=False) initialized to identity
      - "mlp": returns a residual 2-layer MLP adapter initialized to identity
    """
    image_adapter = str(image_adapter).strip().lower()
    if image_adapter == "none":
        return None
    d = int(embedding_dim)
    if image_adapter == "linear":
        lin = nn.Linear(d, d, bias=False).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            lin.weight.copy_(torch.eye(d, device=device, dtype=torch.float32))
        return lin
    if image_adapter == "mlp":
        h = int(hidden_dim) if int(hidden_dim) > 0 else d
        return ResidualMLPAdapter(embedding_dim=d, hidden_dim=h, dropout=float(dropout), device=device)
    raise ValueError(f"Unsupported image_adapter: {image_adapter}")


def save_image_adapter(*, run_dir: Path, adapter: nn.Module | None) -> Optional[Path]:
    """Save adapter weights (if present) to `run_dir/image_adapter.npz`."""
    if adapter is None:
        return None

    out_path = Path(run_dir) / "image_adapter.npz"
    try:
        if isinstance(adapter, nn.Linear):
            w_np = adapter.weight.detach().cpu().numpy()
            np.savez(str(out_path), weight=w_np.astype(np.float32, copy=False))
            return out_path

        if isinstance(adapter, ResidualMLPAdapter):
            np.savez(
                str(out_path),
                fc1_weight=adapter.fc1.weight.detach().cpu().numpy().astype(np.float32, copy=False),
                fc1_bias=adapter.fc1.bias.detach().cpu().numpy().astype(np.float32, copy=False),
                fc2_weight=adapter.fc2.weight.detach().cpu().numpy().astype(np.float32, copy=False),
                fc2_bias=adapter.fc2.bias.detach().cpu().numpy().astype(np.float32, copy=False),
            )
            return out_path

        raise ValueError(f"Unsupported adapter module type: {type(adapter).__name__}")
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to save image adapter weights: {e}") from e


def load_image_adapter(
    *,
    run_dir: Path,
    image_adapter: str,
    embedding_dim: int,
    device: torch.device,
    hidden_dim: int = 0,
    dropout: float = 0.0,
    strict: bool = False,
    warn: bool = True,
) -> nn.Module | None:
    """Load adapter weights from `run_dir/image_adapter.npz` based on config.

    For `image_adapter="linear"`, returns an identity-initialized Linear(D->D) and loads weights if found.
    For `image_adapter="mlp"`, returns a residual MLP adapter (initialized to identity) and loads weights if found.
    If missing:
      - strict=True: raises FileNotFoundError
      - strict=False: returns identity and optionally warns
    """
    image_adapter = str(image_adapter).strip().lower()
    if image_adapter == "none":
        return None

    adapter = init_image_adapter(
        image_adapter=image_adapter,
        embedding_dim=int(embedding_dim),
        device=device,
        hidden_dim=int(hidden_dim),
        dropout=float(dropout),
    )
    assert adapter is not None

    npz_path = Path(run_dir) / "image_adapter.npz"
    if not npz_path.exists():
        if strict:
            raise FileNotFoundError(f"Missing image adapter weights: {npz_path}")
        if warn:
            print(f"[image_adapter] warning: missing weights at {npz_path} (using identity)")
        return adapter

    try:
        npz = np.load(str(npz_path), allow_pickle=False)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Failed to load image adapter weights from {npz_path}: {e}") from e

    d = int(embedding_dim)
    if image_adapter == "linear":
        if not isinstance(adapter, nn.Linear):
            raise RuntimeError("Internal error: expected nn.Linear adapter for image_adapter='linear'")
        if "weight" not in npz:
            raise ValueError(f"Missing 'weight' in: {npz_path}")
        w = npz["weight"]
        if tuple(w.shape) != (d, d):
            raise ValueError(f"Invalid image adapter weight shape {tuple(w.shape)} (expected {(d, d)}) in: {npz_path}")
        with torch.no_grad():
            adapter.weight.copy_(torch.as_tensor(w, dtype=torch.float32, device=device))
        return adapter

    if image_adapter == "mlp":
        if not isinstance(adapter, ResidualMLPAdapter):
            raise RuntimeError("Internal error: expected ResidualMLPAdapter for image_adapter='mlp'")
        for k in ["fc1_weight", "fc1_bias", "fc2_weight", "fc2_bias"]:
            if k not in npz:
                raise ValueError(f"Missing '{k}' in: {npz_path}")
        fc1_w = npz["fc1_weight"]
        fc1_b = npz["fc1_bias"]
        fc2_w = npz["fc2_weight"]
        fc2_b = npz["fc2_bias"]
        if tuple(fc1_w.shape) != tuple(adapter.fc1.weight.shape):
            raise ValueError(
                f"Invalid fc1_weight shape {tuple(fc1_w.shape)} (expected {tuple(adapter.fc1.weight.shape)}) in: {npz_path}"
            )
        if tuple(fc1_b.shape) != tuple(adapter.fc1.bias.shape):
            raise ValueError(
                f"Invalid fc1_bias shape {tuple(fc1_b.shape)} (expected {tuple(adapter.fc1.bias.shape)}) in: {npz_path}"
            )
        if tuple(fc2_w.shape) != tuple(adapter.fc2.weight.shape):
            raise ValueError(
                f"Invalid fc2_weight shape {tuple(fc2_w.shape)} (expected {tuple(adapter.fc2.weight.shape)}) in: {npz_path}"
            )
        if tuple(fc2_b.shape) != tuple(adapter.fc2.bias.shape):
            raise ValueError(
                f"Invalid fc2_bias shape {tuple(fc2_b.shape)} (expected {tuple(adapter.fc2.bias.shape)}) in: {npz_path}"
            )
        with torch.no_grad():
            adapter.fc1.weight.copy_(torch.as_tensor(fc1_w, dtype=torch.float32, device=device))
            adapter.fc1.bias.copy_(torch.as_tensor(fc1_b, dtype=torch.float32, device=device))
            adapter.fc2.weight.copy_(torch.as_tensor(fc2_w, dtype=torch.float32, device=device))
            adapter.fc2.bias.copy_(torch.as_tensor(fc2_b, dtype=torch.float32, device=device))
        return adapter

    raise ValueError(f"Unsupported image_adapter: {image_adapter}")
    return adapter


def load_split_dataclass(*, split_path: Path, rows: List[MitStatesIndexRow]) -> Split:
    """Load a split file (CSV or bias-split JSON) and align to `rows` order."""
    split_path = Path(split_path)
    sample_ids = np.array([int(r.sample_id) for r in rows], dtype=np.int64)

    suf = split_path.suffix.lower()
    if suf == ".csv":
        split_by_sid = load_split_csv_as_dict(split_path)
        fmt: SplitFormat = "split_csv"
        meta: Dict[str, Any] = {"split_csv": str(split_path)}
    elif suf == ".json":
        split_by_sid, meta = load_bias_split_json(split_path)
        fmt = "bias_split_json"
    else:
        raise ValueError(f"Unsupported split extension: {split_path.suffix} (expected .csv or .json)")

    labels = np.empty((int(sample_ids.shape[0]),), dtype=object)
    missing: list[int] = []
    for i, sid in enumerate(sample_ids.tolist()):
        v = split_by_sid.get(int(sid))
        if v is None:
            missing.append(int(sid))
            continue
        labels[i] = str(v)

    if missing:
        preview = ", ".join(str(int(x)) for x in missing[:10])
        raise ValueError(f"Split missing {len(missing)} sample_id rows (e.g. {preview}) in {split_path}")

    return Split(
        labels=labels,
        sample_ids=sample_ids,
        format=fmt,
        source_path=str(split_path),
        meta=meta,
    )

def _sample_from_pool(
    pool: np.ndarray, *, k: int, rng: np.random.Generator, exclude: Optional[int] = None
) -> np.ndarray:
    pool = np.asarray(pool, dtype=np.int64)
    if exclude is not None:
        pool = pool[pool != int(exclude)]
    if k <= 0:
        return np.empty((0,), dtype=np.int64)
    if pool.size == 0:
        return np.empty((0,), dtype=np.int64)
    replace = bool(pool.size < k)
    return rng.choice(pool, size=int(k), replace=replace).astype(np.int64, copy=False)


def _build_pair_pools(
    pair_attr_ids: np.ndarray, pair_obj_ids: np.ndarray, *, n_attrs: int, n_objs: int
) -> Tuple[list[np.ndarray], list[np.ndarray]]:
    by_attr: list[list[int]] = [[] for _ in range(int(n_attrs))]
    by_obj: list[list[int]] = [[] for _ in range(int(n_objs))]
    for pid, (a, o) in enumerate(zip(pair_attr_ids.tolist(), pair_obj_ids.tolist())):
        by_attr[int(a)].append(int(pid))
        by_obj[int(o)].append(int(pid))
    return [np.asarray(v, dtype=np.int64) for v in by_attr], [np.asarray(v, dtype=np.int64) for v in by_obj]

def _build_pair_pools_tensors(
    *,
    pair_attr_ids: torch.Tensor,
    pair_obj_ids: torch.Tensor,
    n_attrs: int,
    n_objs: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build padded pair-id pools for attribute/object-conditioned negative sampling (torch).

    Returns:
      - pool_by_attr: [n_attrs, max_attr_pool] long (pad=-1)
      - len_by_attr:  [n_attrs] long
      - pool_by_obj:  [n_objs,  max_obj_pool] long (pad=-1)
      - len_by_obj:   [n_objs] long
    """
    pair_attr_ids = pair_attr_ids.to(dtype=torch.long, device="cpu").reshape(-1)
    pair_obj_ids = pair_obj_ids.to(dtype=torch.long, device="cpu").reshape(-1)
    if int(pair_attr_ids.numel()) != int(pair_obj_ids.numel()):
        raise ValueError("pair_attr_ids and pair_obj_ids must have the same length")

    by_attr: list[list[int]] = [[] for _ in range(int(n_attrs))]
    by_obj: list[list[int]] = [[] for _ in range(int(n_objs))]
    for pid, (a, o) in enumerate(zip(pair_attr_ids.tolist(), pair_obj_ids.tolist(), strict=True)):
        by_attr[int(a)].append(int(pid))
        by_obj[int(o)].append(int(pid))

    attr_lens = torch.tensor([len(v) for v in by_attr], dtype=torch.long, device=device)
    obj_lens = torch.tensor([len(v) for v in by_obj], dtype=torch.long, device=device)
    max_attr = int(attr_lens.max().item()) if int(attr_lens.numel()) else 0
    max_obj = int(obj_lens.max().item()) if int(obj_lens.numel()) else 0

    pool_by_attr = torch.full((int(n_attrs), max_attr), -1, dtype=torch.long, device=device)
    pool_by_obj = torch.full((int(n_objs), max_obj), -1, dtype=torch.long, device=device)

    for a, ids in enumerate(by_attr):
        if not ids:
            continue
        pool_by_attr[a, : len(ids)] = torch.as_tensor(ids, dtype=torch.long, device=device)
    for o, ids in enumerate(by_obj):
        if not ids:
            continue
        pool_by_obj[o, : len(ids)] = torch.as_tensor(ids, dtype=torch.long, device=device)

    return pool_by_attr, attr_lens, pool_by_obj, obj_lens


def _sample_negatives_for_batch(
    y_pair: torch.Tensor,
    y_attr: torch.Tensor,
    y_obj: torch.Tensor,
    *,
    n_pairs: int,
    pool_by_attr: torch.Tensor,
    len_by_attr: torch.Tensor,
    pool_by_obj: torch.Tensor,
    len_by_obj: torch.Tensor,
    n_neg_same_attr: int,
    n_neg_same_obj: int,
    n_neg_random: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return candidate pair ids of shape [B, 1+K], with positive at column 0 (torch-only)."""
    if int(n_pairs) <= 1:
        raise ValueError("n_pairs must be >= 2 for negative sampling")

    y_pair = y_pair.to(dtype=torch.long).reshape(-1)
    y_attr = y_attr.to(dtype=torch.long).reshape(-1)
    y_obj = y_obj.to(dtype=torch.long).reshape(-1)
    if tuple(y_pair.shape) != tuple(y_attr.shape) or tuple(y_pair.shape) != tuple(y_obj.shape):
        raise ValueError("y_pair, y_attr, y_obj must have the same shape")

    device = y_pair.device
    b = int(y_pair.shape[0])
    k_attr = int(n_neg_same_attr)
    k_obj = int(n_neg_same_obj)
    k_rand = int(n_neg_random)
    k_total = k_attr + k_obj + k_rand

    def _rand_excluding_pos(pos: torch.Tensor, *, k: int) -> torch.Tensor:
        if k <= 0:
            return torch.empty((int(pos.numel()), 0), device=device, dtype=torch.long)
        # Sample in [0, n_pairs-2] then shift to skip pos (per-row).
        r = torch.randint(0, int(n_pairs) - 1, (int(pos.numel()), int(k)), device=device, generator=generator)
        return r + (r >= pos[:, None]).to(dtype=torch.long)

    def _sample_grouped(
        *,
        pool: torch.Tensor,
        lengths: torch.Tensor,
        group_ids: torch.Tensor,
        pos: torch.Tensor,
        k: int,
    ) -> torch.Tensor:
        if k <= 0:
            return torch.empty((b, 0), device=device, dtype=torch.long)
        if int(pool.numel()) == 0 or int(pool.shape[1]) == 0:
            return _rand_excluding_pos(pos, k=k)

        pool_rows = pool[group_ids]  # [B, M]
        row_lens = lengths[group_ids].to(device=device)  # [B]

        # Uniform per-row sampling: floor(U * len).
        u = torch.rand((b, k), device=device, generator=generator)
        denom = row_lens.clamp_min(1).to(dtype=torch.float32)
        idx = torch.floor(u * denom[:, None]).to(dtype=torch.long)  # [B,K]
        idx = idx.clamp_(min=0, max=int(pool_rows.shape[1]) - 1)
        sampled = pool_rows.gather(1, idx)

        # Handle empty pools and excluded positives.
        invalid = (row_lens[:, None] <= 0) | (sampled < 0) | (sampled >= int(n_pairs)) | (sampled == pos[:, None])
        if bool(invalid.any().item()):
            replacement = _rand_excluding_pos(pos, k=k)
            sampled = torch.where(invalid, replacement, sampled)
        return sampled

    neg_same_attr = _sample_grouped(
        pool=pool_by_attr,
        lengths=len_by_attr,
        group_ids=y_attr,
        pos=y_pair,
        k=k_attr,
    )
    neg_same_obj = _sample_grouped(
        pool=pool_by_obj,
        lengths=len_by_obj,
        group_ids=y_obj,
        pos=y_pair,
        k=k_obj,
    )
    neg_random = _rand_excluding_pos(y_pair, k=k_rand)

    out = torch.empty((b, 1 + k_total), device=device, dtype=torch.long)
    out[:, 0] = y_pair
    start = 1
    if k_attr:
        out[:, start : start + k_attr] = neg_same_attr
        start += k_attr
    if k_obj:
        out[:, start : start + k_obj] = neg_same_obj
        start += k_obj
    if k_rand:
        out[:, start : start + k_rand] = neg_random
    return out


def _load_simple_yaml(text: str) -> Dict[str, Any]:
    """Very small YAML subset parser: top-level `key: value` scalars only.

    This keeps the repo runnable without extra dependencies (PyYAML is optional).
    """

    def parse_scalar(raw: str) -> Any:
        s = raw.strip()
        if not s:
            return ""
        if s.startswith(("'", '"')) and s.endswith(("'", '"')) and len(s) >= 2:
            return s[1:-1]
        low = s.lower()
        if low in {"true", "yes", "on"}:
            return True
        if low in {"false", "no", "off"}:
            return False
        if low in {"null", "none", "~"}:
            return None
        try:
            if "." in s or "e" in low:
                return float(s)
            return int(s)
        except Exception:  # noqa: BLE001
            return s

    out: Dict[str, Any] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Unsupported YAML line (expected key: value): {raw_line}")
        key, value = line.split(":", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty YAML key in line: {raw_line}")
        out[key] = parse_scalar(value)
    return out


def _compact_pairs(
    pair_ids: torch.Tensor, attr_ids: torch.Tensor, obj_ids: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remap sparse pair IDs to a compact [0..P-1] space (torch).

    Returns (pair_ids_compact, pair_attr_ids, pair_obj_ids, original_pair_ids).
    """
    pair_ids = pair_ids.to(dtype=torch.long).reshape(-1)
    attr_ids = attr_ids.to(dtype=torch.long).reshape(-1)
    obj_ids = obj_ids.to(dtype=torch.long).reshape(-1)
    if tuple(pair_ids.shape) != tuple(attr_ids.shape) or tuple(pair_ids.shape) != tuple(obj_ids.shape):
        raise ValueError("pair_ids, attr_ids, obj_ids must have the same shape")

    original_pair_ids, pair_ids_compact = torch.unique(pair_ids, sorted=True, return_inverse=True)
    p = int(original_pair_ids.numel())
    n = int(pair_ids.numel())

    # For each compact id k, pick a representative sample index (the first occurrence).
    # Then verify all occurrences match that (attr_id, obj_id).
    arange = torch.arange(n, device=pair_ids.device, dtype=torch.long)
    first = torch.full((p,), n, device=pair_ids.device, dtype=torch.long)
    first.scatter_reduce_(0, pair_ids_compact, arange, reduce="amin", include_self=True)

    pair_attr_ids = attr_ids[first]
    pair_obj_ids = obj_ids[first]

    ok = torch.all(attr_ids == pair_attr_ids[pair_ids_compact]) and torch.all(obj_ids == pair_obj_ids[pair_ids_compact])
    if not bool(ok.item()):
        raise ValueError("Inconsistent (attr_id, obj_id) for the same pair_id")

    return pair_ids_compact, pair_attr_ids, pair_obj_ids, original_pair_ids


def load_mit_states_training_arrays(
    *,
    index_csv: Path,
    cache_dir: Path,
) -> Tuple[List[MitStatesIndexRow], np.ndarray, Dict[str, Any]]:
    all_rows = load_mit_states_index(index_csv)

    index_sha = file_sha256(index_csv)
    meta = read_metadata(cache_dir / "metadata.json")
    spec = CacheSpec(
        dataset=str(meta.get("dataset", "")),
        index_sha256=str(meta.get("index_sha256", "")),
        seed=int(meta.get("seed", -1)),
        backbone_name=str((meta.get("backbone") or {}).get("name", "")),
        backend=str((meta.get("backbone") or {}).get("backend", "")),
        preprocess=str(meta.get("preprocess", "")),
        embedding_dim=int(meta.get("embedding_dim", -1)),
        dtype=str(meta.get("dtype", "")),
    )
    ok, reason = validate_cache(cache_dir, spec, n_samples=len(all_rows))
    if not ok:
        raise RuntimeError(f"Invalid cache at {cache_dir} (reason: {reason})")
    if spec.index_sha256 != index_sha:
        raise RuntimeError("Cache/index mismatch: index_sha256 differs; re-run feature extraction.")

    embeddings_full = np.load(cache_dir / "embeddings.npy").astype(np.float32, copy=False)
    if embeddings_full.shape[0] != len(all_rows):
        raise RuntimeError(f"Expected {len(all_rows)} embeddings, got {embeddings_full.shape[0]}")

    return all_rows, embeddings_full, meta
