from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class EnvProbeConfig:
    input_dim: int
    n_envs: int
    hidden_dim: int = 0  # 0 => linear probe
    dropout: float = 0.0


class EnvProbe(nn.Module):
    def __init__(self, cfg: EnvProbeConfig) -> None:
        super().__init__()
        if int(cfg.input_dim) <= 0:
            raise ValueError("input_dim must be positive")
        if int(cfg.n_envs) <= 1:
            raise ValueError("n_envs must be >= 2")
        if float(cfg.dropout) < 0:
            raise ValueError("dropout must be >= 0")
        if int(cfg.hidden_dim) < 0:
            raise ValueError("hidden_dim must be >= 0")

        self.cfg = cfg
        d_in = int(cfg.input_dim)
        d_h = int(cfg.hidden_dim)
        n = int(cfg.n_envs)

        self.net: nn.Module
        if d_h <= 0:
            self.net = nn.Linear(d_in, n)
        else:
            layers: list[nn.Module] = [nn.Linear(d_in, d_h), nn.ReLU()]
            if float(cfg.dropout):
                layers.append(nn.Dropout(p=float(cfg.dropout)))
            layers.append(nn.Linear(d_h, n))
            self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass(frozen=True)
class ConditionalEnvProbeConfig:
    base_input_dim: int
    n_envs: int
    n_conditions: int
    condition_dim: int = 64
    hidden_dim: int = 0  # 0 => linear probe
    dropout: float = 0.0


class ConditionalEnvProbe(nn.Module):
    """Env probe conditioned on a discrete id (e.g., pair_id or obj_id).

    Implements logits = f([x, emb(cond_id)]).
    """

    def __init__(self, cfg: ConditionalEnvProbeConfig) -> None:
        super().__init__()
        if int(cfg.base_input_dim) <= 0:
            raise ValueError("base_input_dim must be positive")
        if int(cfg.n_envs) <= 1:
            raise ValueError("n_envs must be >= 2")
        if int(cfg.n_conditions) <= 1:
            raise ValueError("n_conditions must be >= 2")
        if int(cfg.condition_dim) <= 0:
            raise ValueError("condition_dim must be positive")
        if float(cfg.dropout) < 0:
            raise ValueError("dropout must be >= 0")
        if int(cfg.hidden_dim) < 0:
            raise ValueError("hidden_dim must be >= 0")

        self.cfg = cfg
        self.cond_emb = nn.Embedding(int(cfg.n_conditions), int(cfg.condition_dim))
        self.probe = EnvProbe(
            EnvProbeConfig(
                input_dim=int(cfg.base_input_dim) + int(cfg.condition_dim),
                n_envs=int(cfg.n_envs),
                hidden_dim=int(cfg.hidden_dim),
                dropout=float(cfg.dropout),
            )
        )

    def forward(self, x: torch.Tensor, cond_id: torch.Tensor) -> torch.Tensor:
        cond_id = cond_id.to(dtype=torch.long).reshape(-1)
        if x.shape[0] != cond_id.shape[0]:
            raise ValueError("x and cond_id must have same batch dimension")
        e = self.cond_emb(cond_id)
        z = torch.cat([x, e], dim=1)
        return self.probe(z)

