from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, gamma: float) -> torch.Tensor:
        ctx.gamma = float(gamma)
        return x

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (-float(ctx.gamma)) * grad_output, None


def grad_reverse(x: torch.Tensor, *, gamma: float) -> torch.Tensor:
    return _GradientReversalFn.apply(x, float(gamma))


@dataclass(frozen=True)
class GRLSchedule:
    gamma_max: float = 1.0
    warmup_epochs: int = 0
    ramp_epochs: int = 10

    def gamma_for_epoch(self, epoch: int) -> float:
        e = int(epoch)
        if e <= int(self.warmup_epochs):
            return 0.0
        if int(self.ramp_epochs) <= 0:
            return float(self.gamma_max)
        t = (e - int(self.warmup_epochs)) / float(self.ramp_epochs)
        t = max(0.0, min(1.0, t))
        return float(self.gamma_max) * float(t)


class GradientReversal(nn.Module):
    def __init__(self, *, gamma: float = 1.0) -> None:
        super().__init__()
        self.gamma = float(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grad_reverse(x, gamma=float(self.gamma))

