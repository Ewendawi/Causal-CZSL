from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import torch

InvMethod = Literal["group_var", "group_dro"]


@dataclass(frozen=True)
class InvarianceStats:
    group_ids: torch.Tensor  # [G] (original ids, e.g. env_cluster)
    group_means: torch.Tensor  # [G] mean loss per group
    penalty: torch.Tensor  # scalar


def group_mean(values: torch.Tensor, group_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-group means for arbitrary (possibly non-contiguous) integer group ids.

    Returns (unique_group_ids, group_means), both on the same device as inputs.
    """
    values = values.reshape(-1)
    group_ids = group_ids.to(dtype=torch.long).reshape(-1)
    if int(values.numel()) != int(group_ids.numel()):
        raise ValueError("values and group_ids must have the same number of elements")
    if int(values.numel()) == 0:
        return group_ids.new_zeros((0,)), values.new_zeros((0,))

    unique_ids, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
    g = int(unique_ids.numel())
    sums = values.new_zeros((g,))
    counts = values.new_zeros((g,))

    sums.scatter_add_(0, inverse, values)
    ones = torch.ones_like(values, dtype=values.dtype)
    counts.scatter_add_(0, inverse, ones)

    means = sums / torch.clamp(counts, min=1.0)
    return unique_ids, means


def invariance_penalty(group_means: torch.Tensor, *, method: InvMethod) -> torch.Tensor:
    group_means = group_means.reshape(-1)
    if int(group_means.numel()) <= 1:
        return group_means.new_zeros(())

    if method == "group_var":
        mu = torch.mean(group_means)
        return torch.mean((group_means - mu) ** 2)

    if method == "group_dro":
        # A simple "worst-group gap" penalty: 0 iff all group means equal.
        mu = torch.mean(group_means)
        return torch.max(group_means) - mu

    raise ValueError(f"Unknown invariance method: {method}")


def invariance_from_per_sample_losses(
    per_sample_losses: torch.Tensor, group_ids: torch.Tensor, *, method: InvMethod
) -> InvarianceStats:
    gids, means = group_mean(per_sample_losses, group_ids)
    pen = invariance_penalty(means, method=method)
    return InvarianceStats(group_ids=gids, group_means=means, penalty=pen)

