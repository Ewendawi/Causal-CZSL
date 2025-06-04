from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from CausalCZSL.eval.eval_czsl import evaluate_model, posthoc_env_probe_eval
from CausalCZSL.metrics.czsl import evaluate_czsl_classification
from CausalCZSL.models.czsl_baseline import CZSLBaseline
from CausalCZSL.models.env_probe import ConditionalEnvProbe, ConditionalEnvProbeConfig, EnvProbe, EnvProbeConfig
from CausalCZSL.models.grl import GRLSchedule, grad_reverse
from CausalCZSL.train.losses import InvMethod, invariance_from_per_sample_losses
from CausalCZSL.train.train_utils import (
    _build_pair_pools_tensors,
    _load_simple_yaml,
    init_image_adapter,
    save_image_adapter,
    _sample_negatives_for_batch,
)
from CausalCZSL.train.dataloader import build_dataloader, TrainingDataset, TrainingBatch

@dataclass(frozen=True)
class BaselineTrainConfig:
    dataset: str = "mit_states"
    index_csv: str = "data/mit_states/mit_states_index.csv"
    cache_dir: str = "data/mit_states/cache"
    run_dir: str = "artifacts/runs/baseline"
    seed: int = 0
    device: str = "cpu"  # {"cpu", "cuda", "cuda:0", "mps", "auto"}

    epochs: int = 20
    batch_size: int = 128
    lr: float = 0.3
    weight_decay: float = 0.0
    temperature: float = 1.0

    optimizer: str = "adamw"  # {"adamw", "sgd"}
    sgd_momentum: float = 0.9
    adamw_beta1: float = 0.9
    adamw_beta2: float = 0.999
    adamw_eps: float = 1e-8

    patience: int = 5
    normalize_image_embeddings: bool = True
    normalize_pair_embeddings: bool = True

    # sampled contrastive loss with hard negatives
    loss: str = "softmax"  # {"softmax", "sampled_nce"}
    n_negatives: int = 255
    n_neg_same_attr: int = 64
    n_neg_same_obj: int = 64
    n_neg_random: int = 127

    # more expressive composition in CZSLBaseline
    composition: str = "add"  # {"add", "gated_interaction"}

    # structural regularization
    decouple_lambda: float = 0.0

    # invariance penalty across environments.
    env_csv: Optional[str] = None  # CSV with columns: sample_id,env_cluster (from T2.1)
    lambda_inv: float = 0.0
    inv_method: str = "group_var"  # {"group_var", "group_dro"}

    # adversarial env confusion (GRL).
    lambda_adv: float = 0.0
    gamma_adv_max: float = 0.0
    gamma_adv_warmup_epochs: int = 0
    gamma_adv_ramp_epochs: int = 10

    image_adapter: str = "none"  # {"none", "linear", "mlp"}
    image_adapter_hidden_dim: int = 0  # for mlp; 0 => defaults to embedding_dim
    image_adapter_dropout: float = 0.0  # for mlp

    enable_env_probe: bool = False
    env_probe_condition: str = "none"  # {"none","pair","obj"}
    env_probe_hidden_dim: int = 0
    env_probe_condition_dim: int = 0

    env_probe_lr_mult: float = 1.0
    posthoc_env_probe_lr: float = 0.005
    posthoc_env_probe_epochs: int = 3

    limit_stratified: Optional[int] = None  # optional cap for debugging (stratified by pair within splits)
    split_file: str = "data/mit_states/mit_states_splits.csv"  # csv for normal split; json for bias splits

    # GZSL / generalized closed-world metrics (Seen/Unseen/HM + bias sweep AUC).
    # Bias sweep follows the common "calibrated stacking" idea: add a constant to unseen logits.
    eval_bias_min: float = -5.0
    eval_bias_max: float = 5.0
    eval_bias_steps: int = 81

    @staticmethod
    def needs_env_ids(cfg: BaselineTrainConfig) -> bool:
        return bool(float(cfg.lambda_inv)) or bool(cfg.enable_env_probe)

def resolve_device(spec: Any, *, fallback: torch.device = torch.device("cpu")) -> torch.device:
    if spec is None:
        return fallback
    if isinstance(spec, torch.device):
        return spec

    raw = str(spec).strip()
    if not raw:
        return fallback
    low = raw.lower()

    if low == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and bool(mps.is_available()):
            return torch.device("mps")
        return torch.device("cpu")

    if low.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device='{raw}', but CUDA is not available in this PyTorch build.")
    if low == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not bool(mps.is_available()):
            raise RuntimeError(f"Requested device='{raw}', but MPS is not available in this PyTorch build.")

    try:
        return torch.device(raw)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Invalid device string: {raw!r}") from e


def load_config(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except Exception:
            return _load_simple_yaml(path.read_text(encoding="utf-8"))
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raise ValueError(f"Unsupported config extension: {path.suffix}")


def resolve_config(cfg: Dict[str, Any], *, seed_override: Optional[int] = None) -> BaselineTrainConfig:
    merged = dict(asdict(BaselineTrainConfig()))
    merged.update(cfg or {})
    # Back-compat: older configs used `limit` (first-N). We now prefer `limit_stratified`.
    if "limit_stratified" not in merged and "limit" in (cfg or {}):
        merged["limit_stratified"] = (cfg or {}).get("limit")
    if seed_override is not None:
        merged["seed"] = int(seed_override)
    return BaselineTrainConfig(**merged)


def _compute_sampled_nce_loss(
    *,
    model: CZSLBaseline,
    batch: TrainingBatch,
    xb: torch.Tensor,
    pair_attr_ids_t: torch.Tensor,
    pair_obj_ids_t: torch.Tensor,
    n_pairs: int,
    pool_by_attr: torch.Tensor,
    len_by_attr: torch.Tensor,
    pool_by_obj: torch.Tensor,
    len_by_obj: torch.Tensor,
    n_negatives: int,
    n_neg_same_attr: int,
    n_neg_same_obj: int,
    n_neg_random: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if int(n_negatives) != int(n_neg_same_attr) + int(n_neg_same_obj) + int(n_neg_random):
        raise ValueError("n_negatives must equal n_neg_same_attr + n_neg_same_obj + n_neg_random")

    yb = batch.pair_id
    y_attr_b = batch.attr_id
    y_obj_b = batch.obj_id

    def _dedup_logits_by_id(ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Set logits of duplicate ids (per-row) to -inf; keeps first occurrence."""
        if ids.numel() == 0:
            return logits
        sorted_ids, sort_idx = ids.sort(dim=1)
        sorted_logits = logits.gather(1, sort_idx)
        dup = sorted_ids[:, 1:] == sorted_ids[:, :-1]
        dup_mask = torch.cat([torch.zeros((int(ids.shape[0]), 1), device=ids.device, dtype=torch.bool), dup], dim=1)
        sorted_logits = sorted_logits.masked_fill(dup_mask, float("-inf"))
        out = torch.empty_like(logits)
        out.scatter_(1, sort_idx, sorted_logits)
        return out

    # Two-stage sampling:
    #  1) over-sample a larger candidate set
    #  2) pick hardest negatives for the current model (highest logits), after dedup
    k_attr = int(n_neg_same_attr)
    k_obj = int(n_neg_same_obj)
    k_rand = int(n_neg_random)
    k_total = k_attr + k_obj + k_rand

    # Over-sample factor; keeps memory bounded while improving coverage.
    mult = 4
    k_pool_total = min(int(n_pairs) - 1, int(k_total) * int(mult))
    if k_pool_total <= int(k_total):
        k_pool_total = int(k_total)

    # Preserve the original mix ratios as much as possible.
    if int(k_total) > 0:
        k_attr_pool = int(round(k_pool_total * (k_attr / k_total)))
        k_obj_pool = int(round(k_pool_total * (k_obj / k_total)))
        k_rand_pool = int(k_pool_total - k_attr_pool - k_obj_pool)
    else:
        k_attr_pool, k_obj_pool, k_rand_pool = 0, 0, 0

    # Ensure non-negative and sum == k_pool_total (small rounding fixups).
    k_attr_pool = max(0, int(k_attr_pool))
    k_obj_pool = max(0, int(k_obj_pool))
    k_rand_pool = max(0, int(k_rand_pool))
    delta = int(k_pool_total - (k_attr_pool + k_obj_pool + k_rand_pool))
    if delta != 0:
        k_rand_pool = max(0, int(k_rand_pool + delta))

    candidates_pool = _sample_negatives_for_batch(
        y_pair=yb,
        y_attr=y_attr_b,
        y_obj=y_obj_b,
        n_pairs=n_pairs,
        pool_by_attr=pool_by_attr,
        len_by_attr=len_by_attr,
        pool_by_obj=pool_by_obj,
        len_by_obj=len_by_obj,
        n_neg_same_attr=int(k_attr_pool),
        n_neg_same_obj=int(k_obj_pool),
        n_neg_random=int(k_rand_pool),
        generator=generator,
    )  # [B, 1+K_pool]

    cand_attr = pair_attr_ids_t[candidates_pool]
    cand_obj = pair_obj_ids_t[candidates_pool]
    w = model.compose(cand_attr, cand_obj)  # [B,1+K_pool,D]
    logits_pool = torch.sum(xb[:, None, :] * w, dim=2) / float(model.temperature)  # [B,1+K_pool]

    # Hard negative mining within the sampled pool (deduped).
    if int(k_pool_total) > int(k_total) and int(k_total) > 0:
        logits_pos = logits_pool[:, :1]
        cand_neg = candidates_pool[:, 1:]
        logits_neg = logits_pool[:, 1:]
        logits_neg = _dedup_logits_by_id(cand_neg, logits_neg)

        top_idx = logits_neg.topk(k=int(k_total), dim=1).indices
        # cand_neg_hard = cand_neg.gather(1, top_idx)
        logits_neg_hard = logits_neg.gather(1, top_idx)
        logits = torch.cat([logits_pos, logits_neg_hard], dim=1)
    else:
        logits = logits_pool

    targets = torch.zeros((int(logits.shape[0]),), dtype=torch.long, device=xb.device)
    return F.cross_entropy(logits, targets, reduction="none")

def _compute_softmax_loss(
    *,
    model: CZSLBaseline,
    batch: TrainingBatch,
    xb: torch.Tensor,
    pair_attr_ids_t: torch.Tensor,
    pair_obj_ids_t: torch.Tensor,
) -> torch.Tensor:
    yb = batch.pair_id
    logits = model.logits(xb, pair_attr_ids_t, pair_obj_ids_t)  # [B,P]
    return F.cross_entropy(logits, yb, reduction="none")

def _apply_decouple_regularization(
    batch_loss_t: torch.Tensor,
    *,
    model: CZSLBaseline,
    y_attr_t: torch.Tensor,
    y_obj_t: torch.Tensor,
    decouple_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not float(decouple_lambda):
        return batch_loss_t, torch.tensor(0.0, device=batch_loss_t.device)

    a = model.attr_embeddings[y_attr_t]
    o = model.obj_embeddings[y_obj_t]
    an = F.normalize(a, dim=1, eps=1e-12)
    on = F.normalize(o, dim=1, eps=1e-12)
    dot = torch.sum(an * on, dim=1)
    decouple_penalty = torch.mean(dot**2)
    decouple_loss = float(decouple_lambda) * decouple_penalty

    return batch_loss_t + decouple_loss, decouple_loss


def _apply_invariance_regularization(
    batch_loss_t: torch.Tensor,
    *,
    per_sample_loss_t: torch.Tensor,
    env_ids_t: Optional[torch.Tensor],
    lambda_inv: float,
    inv_method: str,
    epoch_inv: list[float],
    epoch_inv_loss: list[float],
    train_group_sums: dict[int, float],
    train_group_counts: dict[int, int],
) -> torch.Tensor:
    if not float(lambda_inv):
        return batch_loss_t
    if env_ids_t is None:
        raise ValueError("lambda_inv requires env_ids_t")

    method: InvMethod = str(inv_method)  # type: ignore[assignment]
    env_b = env_ids_t
    stats = invariance_from_per_sample_losses(per_sample_loss_t, env_b, method=method)
    inv_loss = float(lambda_inv) * stats.penalty
    batch_loss_t = batch_loss_t + inv_loss

    epoch_inv.append(float(stats.penalty.detach().cpu().item()))
    epoch_inv_loss.append(float(inv_loss.detach().cpu().item()))

    # Aggregate train group losses across the epoch (as per-sample means per env).
    for gid, gmean in zip(
        stats.group_ids.detach().cpu().tolist(),
        stats.group_means.detach().cpu().tolist(),
        strict=True,
    ):
        train_group_sums[int(gid)] = float(train_group_sums.get(int(gid), 0.0)) + float(gmean)
        train_group_counts[int(gid)] = int(train_group_counts.get(int(gid), 0)) + 1

    return batch_loss_t


def _apply_env_adversary_loss(
    batch_loss_t: torch.Tensor,
    *,
    env_probe: Optional[nn.Module],
    env_yb: Optional[torch.Tensor],
    xb: torch.Tensor,
    gamma: float,
    lambda_adv: float,
    epoch_env_loss: list[float],
    epoch_env_acc: list[float],
    cond_id: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if env_probe is None:
        return batch_loss_t
    if env_yb is None:
        raise ValueError("env_probe requires env_yb")

    xb_grl = grad_reverse(xb, gamma=gamma)
    env_logits = env_probe(xb_grl, cond_id) if cond_id is not None else env_probe(xb_grl)
    env_loss_t = F.cross_entropy(env_logits, env_yb)
    lam_env_loss = lambda_adv * env_loss_t
    batch_loss_t = batch_loss_t + lam_env_loss
    epoch_env_loss.append(float(lam_env_loss.detach().cpu().item()))
    with torch.no_grad():
        pred = torch.argmax(env_logits, dim=1)
        epoch_env_acc.append(float(torch.mean((pred == env_yb).to(dtype=torch.float32)).item()))
    return batch_loss_t


def _prepare_env_probe(
    *,
    env_ids_t: Optional[torch.Tensor],
    enable_env_probe: bool,
    gamma_adv_max: float,
    gamma_adv_warmup_epochs: int,
    gamma_adv_ramp_epochs: int,
    env_probe_hidden_dim: int,
    env_probe_condition: str,
    env_probe_condition_dim: int,
    n_pairs: int,
    n_objects: int,
    embedding_dim: int,
    device: torch.device,
) -> tuple[Optional[nn.Module], Optional[Dict[int, int]], Optional[torch.Tensor], Optional[GRLSchedule]]:
    if not bool(enable_env_probe) or env_ids_t is None :
        return None, None, None, None

    unique_env = torch.unique(env_ids_t.detach().cpu(), sorted=True)
    if int(unique_env.numel()) <= 1:
        raise ValueError("env probe requires at least 2 environment ids")

    env_map = {int(e.item()): i for i, e in enumerate(unique_env)}
    env_y_all = torch.as_tensor(
        np.vectorize(lambda v: env_map[int(v)], otypes=[np.int64])(env_ids_t.detach().cpu().numpy()),
        dtype=torch.long,
        device=device,
    )
    cond = str(env_probe_condition).strip().lower()
    if cond not in {"none", "pair", "obj"}:
        raise ValueError(
            f"Invalid env_probe_condition: {env_probe_condition} (expected none|pair|obj)"
        )
    cond_dim_eff = int(env_probe_condition_dim) if int(env_probe_condition_dim) > 0 else 64

    if cond == "none":
        env_probe: nn.Module = EnvProbe(
            EnvProbeConfig(
                input_dim=int(embedding_dim),
                n_envs=int(unique_env.numel()),
                hidden_dim=int(env_probe_hidden_dim),
            )
        )
    else:
        n_conditions = int(n_pairs) if cond == "pair" else int(n_objects)
        env_probe = ConditionalEnvProbe(
            ConditionalEnvProbeConfig(
                base_input_dim=int(embedding_dim),
                n_envs=int(unique_env.numel()),
                n_conditions=int(n_conditions),
                condition_dim=int(cond_dim_eff),
                hidden_dim=int(env_probe_hidden_dim),
            )
        )

    env_probe = env_probe.to(device=device)

    schedule: Optional[GRLSchedule] = None
    if float(gamma_adv_max):
        schedule = GRLSchedule(
            gamma_max=float(gamma_adv_max),
            warmup_epochs=int(gamma_adv_warmup_epochs),
            ramp_epochs=int(gamma_adv_ramp_epochs),
        )

    return env_probe, env_map, env_y_all, schedule


def train_baseline_czsl(
    *,
    dataset: TrainingDataset,
    config: BaselineTrainConfig | Dict[str, Any],
    run_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg = config if isinstance(config, BaselineTrainConfig) else resolve_config(config)

    if int(cfg.epochs) <= 0:
        raise ValueError(f"epochs must be positive, got {cfg.epochs}")
    if int(cfg.patience) < 0:
        raise ValueError(f"patience must be non-negative, got {cfg.patience}")

    device = resolve_device(cfg.device)
    if run_dir is None:
        run_dir = Path(cfg.run_dir) / f"{cfg.dataset}_seed{cfg.seed}"

    env_ids_t: Optional[torch.Tensor] = None
    if BaselineTrainConfig.needs_env_ids(cfg):
        if dataset.env_ids is None:
            raise ValueError(
                "lambda_inv/gamma_adv_max/enable_env_probe requires dataset.env_ids (per-sample environment ids); "
                "load the dataset with env_csv enabled"
            )
        pair_ids_raw_t = dataset.pair_ids_raw.to(device=device, dtype=torch.long).reshape(-1)
        env_ids_t = dataset.env_ids.to(device=device, dtype=torch.long).reshape(-1)
        if int(env_ids_t.numel()) != int(pair_ids_raw_t.numel()):
            raise ValueError("env_ids must have the same length as pair_ids")

    n_attrs = dataset.n_attributes
    n_objs = dataset.n_objects
    n_pairs = dataset.n_pairs

    # Model + optional adapters/probes are trained jointly with a single optimizer below.
    model = CZSLBaseline.init(
        n_attrs=n_attrs,
        n_objs=n_objs,
        embedding_dim=dataset.dim,
        seed=int(cfg.seed),
        temperature=float(cfg.temperature),
        normalize_pair_embeddings=bool(cfg.normalize_pair_embeddings),
        composition=str(cfg.composition),
    )
    model.to(device)
    model.train()

    

    # Optional environment adversary (GRL) + probe; only initialized when enabled and env_ids are provided.
    env_probe, env_map, env_y_all, schedule = _prepare_env_probe(
        env_ids_t=env_ids_t,
        enable_env_probe=bool(cfg.enable_env_probe),
        gamma_adv_max=float(cfg.gamma_adv_max),
        gamma_adv_warmup_epochs=int(cfg.gamma_adv_warmup_epochs),
        gamma_adv_ramp_epochs=int(cfg.gamma_adv_ramp_epochs),
        env_probe_hidden_dim=int(cfg.env_probe_hidden_dim),
        env_probe_condition=str(cfg.env_probe_condition),
        env_probe_condition_dim=int(cfg.env_probe_condition_dim),
        n_pairs=int(n_pairs),
        n_objects=int(n_objs),
        embedding_dim=dataset.dim,
        device=device,
    )
    adapter = None
    if env_probe is not None:
        image_adapter = str(cfg.image_adapter)
        if image_adapter not in {"none", "linear", "mlp"}:
            raise ValueError(f"Unsupported image_adapter: {image_adapter}")
        adapter = init_image_adapter(
            image_adapter=image_adapter,
            embedding_dim=int(dataset.dim),
            device=device,
            hidden_dim=int(getattr(cfg, "image_adapter_hidden_dim", 0)),
            dropout=float(getattr(cfg, "image_adapter_dropout", 0.0)),
        )

    # RNG for torch-based negative sampling (kept separate from global torch RNG).
    try:
        neg_gen: torch.Generator | None = torch.Generator(device=device)
        neg_gen.manual_seed(int(cfg.seed))
    except Exception:
        neg_gen = None
    best_val_top1 = float("-inf")
    best_val_loss = float("inf")
    min_val_loss = float("inf")
    best_epoch = -1
    epochs_no_improve = 0

    best_test_top1 = float("-inf")
    best_test_epoch = -1

    history: list[Dict[str, float]] = []
    run_dir.mkdir(parents=True, exist_ok=True)
    best_path = run_dir / "model_best.npz"

    # Precompute pair pools once; used every batch for hard negative sampling.
    pool_by_attr, len_by_attr, pool_by_obj, len_by_obj = _build_pair_pools_tensors(
        pair_attr_ids=dataset.pair_attr_ids.detach(),
        pair_obj_ids=dataset.pair_obj_ids.detach(),
        n_attrs=n_attrs,
        n_objs=n_objs,
        device=device,
    )

    param_groups: list[Dict[str, Any]] = []
    param_groups.append({"params": list(model.parameters())})
    if adapter is not None:
        param_groups.append({"params": list(adapter.parameters())})
    if env_probe is not None:
        lr_probe = float(cfg.lr) * float(cfg.env_probe_lr_mult)
        param_groups.append({"params": list(env_probe.parameters()), "lr": lr_probe})

    optim_name = str(getattr(cfg, "optimizer", "sgd")).strip().lower()
    if optim_name == "adamw":
        optim = torch.optim.AdamW(
            param_groups,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            betas=(float(cfg.adamw_beta1), float(cfg.adamw_beta2)),
            eps=float(cfg.adamw_eps),
        )
    elif optim_name == "sgd":
        optim = torch.optim.SGD(
            param_groups,
            lr=float(cfg.lr),
            weight_decay=float(cfg.weight_decay),
            momentum=float(cfg.sgd_momentum),
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optim_name!r} (expected 'adamw' or 'sgd')")

    loss_name = str(cfg.loss)
    train_loader = build_dataloader(
        ds=dataset,
        split="train",
        batch_size=int(cfg.batch_size),
        shuffle=True,
        seed=int(cfg.seed),
    )

    eval_dataloaders: Dict[str, torch.utils.data.DataLoader] = {}
    for split_name in ["val", "test", "ood_test"]:
        split_loader = build_dataloader(
            ds=dataset,
            split=split_name,
            batch_size=int(cfg.batch_size),
            shuffle=False,
            seed=int(cfg.seed),
        )
        if split_loader is None:
            continue
        eval_dataloaders[split_name] = split_loader

    pair_attr_ids = dataset.pair_attr_ids.to(device=device, dtype=torch.long)
    pair_obj_ids = dataset.pair_obj_ids.to(device=device, dtype=torch.long)

    for epoch in range(1, int(cfg.epochs) + 1):
        epoch_losses: list[float] = []

        epoch_sample_losses: list[float] = []

        epoch_decouple: list[float] = []

        epoch_inv: list[float] = []
        epoch_inv_loss: list[float] = []

        train_group_sums: dict[int, float] = {}
        train_group_counts: dict[int, int] = {}
        epoch_env_loss: list[float] = []
        epoch_env_acc: list[float] = []
        gamma = float(schedule.gamma_for_epoch(epoch) if schedule is not None else 0.0)

        for _batch in tqdm(train_loader, desc=f"Epoch {epoch}/{int(cfg.epochs)}"):

            batch = _batch.to(device=device)
            idx_b = batch.idx

            optim.zero_grad(set_to_none=True)

            xb = batch.x
            if adapter is not None:
                xb = adapter(xb.to(dtype=torch.float32))

            per_sample_loss_t = None
            if loss_name == "sampled_nce":
                per_sample_loss_t = _compute_sampled_nce_loss(
                    model=model,
                    batch=batch,
                    xb=xb,
                    pair_attr_ids_t=pair_attr_ids,
                    pair_obj_ids_t=pair_obj_ids,
                    n_pairs=n_pairs,
                    pool_by_attr=pool_by_attr,
                    len_by_attr=len_by_attr,
                    pool_by_obj=pool_by_obj,
                    len_by_obj=len_by_obj,
                    n_negatives=int(cfg.n_negatives),
                    n_neg_same_attr=int(cfg.n_neg_same_attr),
                    n_neg_same_obj=int(cfg.n_neg_same_obj),
                    n_neg_random=int(cfg.n_neg_random),
                    generator=neg_gen,
                )
            elif loss_name == "softmax":
                per_sample_loss_t = _compute_softmax_loss(
                    model=model,
                    batch=batch,
                    xb=xb,
                    pair_attr_ids_t=pair_attr_ids,
                    pair_obj_ids_t=pair_obj_ids,
                )
            else:
                raise ValueError(f"Unsupported loss: {loss_name}")

            batch_loss_t = torch.mean(per_sample_loss_t)
            epoch_sample_losses.append(batch_loss_t.detach().cpu().item())

            batch_loss_t, decouple_loss = _apply_decouple_regularization(
                batch_loss_t,
                model=model,
                y_attr_t=batch.attr_id,
                y_obj_t=batch.obj_id,
                decouple_lambda=float(cfg.decouple_lambda),
            )
            epoch_decouple.append(float(decouple_loss.detach().cpu().item()))

            batch_loss_t = _apply_invariance_regularization(
                batch_loss_t,
                per_sample_loss_t=per_sample_loss_t,
                env_ids_t=batch.env_id,
                lambda_inv=float(cfg.lambda_inv),
                inv_method=str(cfg.inv_method),
                epoch_inv=epoch_inv,
                epoch_inv_loss=epoch_inv_loss,
                train_group_sums=train_group_sums,
                train_group_counts=train_group_counts,
            )

            env_yb = env_y_all[idx_b] if env_y_all is not None else None

            cond = str(cfg.env_probe_condition).strip().lower()
            if cond == "pair":
                cond_id = batch.pair_id
            elif cond == "obj":
                cond_id = batch.obj_id
            else:
                cond_id = None

            batch_loss_t = _apply_env_adversary_loss(
                batch_loss_t,
                env_yb=env_yb,
                env_probe=env_probe,
                xb=xb,
                lambda_adv=float(cfg.lambda_adv),
                gamma=gamma,
                epoch_env_loss=epoch_env_loss,
                epoch_env_acc=epoch_env_acc,
                cond_id=cond_id,
            )

            batch_loss_t.backward()
            optim.step()

            epoch_losses.append(float(batch_loss_t.detach().cpu().item()))

        model.eval()

        split_metrics: Dict[str, Dict[str, float]] = {}
        for split_name, val_loader in eval_dataloaders.items():
            split_ds:TrainingDataset = val_loader.dataset  # type: ignore[attr-defined]
            split_x = split_ds.embeddings.to(device=device, dtype=torch.float32)
            if adapter is not None:
                with torch.inference_mode():
                    split_x = adapter(split_x)
            _metrics = evaluate_czsl_classification(
                model=model,
                image_embeddings=split_x,
                pair_ids_true=split_ds.pair_ids,
                pair_attr_ids=split_ds.pair_attr_ids,
                pair_obj_ids=split_ds.pair_obj_ids,
                batch_size=int(cfg.batch_size),
                desc=f"Evaluating ({split_name})",
            )
            split_metrics[split_name] = _metrics

        model.train()
        val_loss = float(split_metrics["val"]["loss"])
        val_top1 = float(split_metrics["val"].get("top1", 0.0))
        test_top1 = float(split_metrics["test"].get("top1", 0.0))
        ood_test_top1 = float(split_metrics.get("ood_test", {}).get("top1", 0.0))
        train_group_losses = {}
        if train_group_sums:
            train_group_losses = {  
                str(k): float(train_group_sums[k] / max(train_group_counts[k], 1)) for k in sorted(train_group_sums)
            } 

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(np.mean(epoch_losses)),
                "train_sample_loss": float(np.mean(epoch_sample_losses)),
                "train_decouple_loss": float(np.mean(epoch_decouple)) if epoch_decouple else 0.0,
                "val_loss": val_loss,
                "val_top1": val_top1,
                "test_top1": test_top1,
                "ood_test_top1": ood_test_top1,
                "inv_penalty": float(np.mean(epoch_inv)) if epoch_inv else 0.0,
                "inv_loss": float(np.mean(epoch_inv_loss)) if epoch_inv_loss else 0.0,  
                "train_group_losses": train_group_losses,
                "adv_gamma": float(gamma),
                "env_adv_loss": float(np.mean(epoch_env_loss)) if epoch_env_loss else 0.0,
                "env_adv_acc": float(np.mean(epoch_env_acc)) if epoch_env_acc else 0.0,
            }
        )

        print(
            f"Epoch {epoch}: train_loss={history[-1]['train_loss']:.6f} "
            f"val_loss={val_loss:.6f} val_top1={val_top1:.4f} test_top1={test_top1:.4f}"
            f"\n  Sample_loss={history[-1]['train_sample_loss']:.6f}"
        )

        if epoch_decouple:
            print(f"  Decouple Loss={history[-1]['train_decouple_loss']:.6f}")
        if epoch_inv:
            print(
                f"  Invariance Penalty={history[-1]['inv_penalty']:.6f}"
                f" Inv Loss={history[-1]['inv_loss']:.6f}"
            )

        if epoch_env_loss:
            print(
                f"  Env Adv Loss={history[-1]['env_adv_loss']:.6f} "
                f"Env Adv Acc={history[-1]['env_adv_acc']:.4f} (gamma={history[-1]['adv_gamma']:.4f})"
            )

        if not np.isfinite(test_top1):
            raise RuntimeError("Training diverged: non-finite test top1")

        if val_loss < min_val_loss - 1e-8:
            min_val_loss = val_loss

        if val_top1 > best_val_top1 + 1e-12:
            best_val_top1 = val_top1
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            model.save_npz(str(best_path))
        else:
            epochs_no_improve += 1

        if test_top1 > best_test_top1 + 1e-12:
            best_test_top1 = test_top1
            best_test_epoch = epoch

        if int(cfg.patience) and epochs_no_improve >= int(cfg.patience):
            break

    if best_path.exists():
        model = CZSLBaseline.load_npz(str(best_path))

    eval_out = evaluate_model(
        model=model,
        dataset=dataset,
        image_adapter=adapter,
        batch_size=max(256, int(cfg.batch_size)),
        seed=int(cfg.seed),
        eval_bias_max=float(cfg.eval_bias_max),
        eval_bias_min=float(cfg.eval_bias_min),
        eval_bias_steps=int(cfg.eval_bias_steps),
    )

    posthoc_env = posthoc_env_probe_eval(
        dataset=dataset,
        adapter=adapter,
        seed=int(cfg.seed),
        env_probe_hidden_dim=int(cfg.env_probe_hidden_dim),
        condition=str(cfg.env_probe_condition),
        condition_dim=int(cfg.env_probe_condition_dim),
        lr=float(cfg.posthoc_env_probe_lr),
        epochs=int(cfg.posthoc_env_probe_epochs),
        batch_size_train=int(cfg.batch_size),
    )

    save_image_adapter(run_dir=run_dir, adapter=adapter)

    out: Dict[str, Any] = {
        "best_val_epoch": int(best_epoch),
        "best_val_top1": float(best_val_top1),
        "best_val_loss": float(best_val_loss),
        "min_val_loss": float(min_val_loss),
        "best_test_top1": float(best_test_top1),
        "best_test_epoch": int(best_test_epoch),
        "n_pairs": int(n_pairs),
        # "original_pair_ids": original_pair_ids.astype(int).tolist(),
        "n_attrs": int(n_attrs),
        "n_objs": int(n_objs),
        "history": history,
        "model_shapes": {"attr": list(model.attr_embeddings.shape), "obj": list(model.obj_embeddings.shape)},
        "model_path": str(best_path) if best_path.exists() else None,
        "eval": eval_out,
        "posthoc_env_probe": posthoc_env,
    }
    return out
