from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class CZSLBaseline(nn.Module):
    """Factorized (attribute, object) embeddings with simple pair composition."""

    def __init__(
        self,
        *,
        attr_embeddings: torch.Tensor,  # [A,D]
        obj_embeddings: torch.Tensor,  # [O,D]
        temperature: float = 1.0,
        normalize_pair_embeddings: bool = True,
        composition: str = "add",  # {"add", "gated_interaction"}
        gate_attr: Optional[torch.Tensor] = None,  # [D]
        gate_obj: Optional[torch.Tensor] = None,  # [D]
        gate_bias: Optional[torch.Tensor] = None,  # [D]
        interaction_scale: Optional[torch.Tensor] = None,  # [D]
    ) -> None:
        super().__init__()
        if float(temperature) <= 0:
            raise ValueError("temperature must be positive")
        composition = str(composition)
        if composition not in {"add", "gated_interaction"}:
            raise ValueError(f"Unsupported composition: {composition}")

        self.attr_embeddings = nn.Parameter(attr_embeddings.to(dtype=torch.float32))
        self.obj_embeddings = nn.Parameter(obj_embeddings.to(dtype=torch.float32))

        self.temperature = float(temperature)
        self.normalize_pair_embeddings = bool(normalize_pair_embeddings)
        self.composition = composition

        if composition == "gated_interaction":
            if gate_attr is None or gate_obj is None or gate_bias is None or interaction_scale is None:
                raise ValueError("Missing gate tensors for composition='gated_interaction'")
            self.gate_attr = nn.Parameter(gate_attr.to(dtype=torch.float32))
            self.gate_obj = nn.Parameter(gate_obj.to(dtype=torch.float32))
            self.gate_bias = nn.Parameter(gate_bias.to(dtype=torch.float32))
            self.interaction_scale = nn.Parameter(interaction_scale.to(dtype=torch.float32))
        else:
            self.gate_attr = None
            self.gate_obj = None
            self.gate_bias = None
            self.interaction_scale = None

    @classmethod
    def init(
        cls,
        *,
        n_attrs: int,
        n_objs: int,
        embedding_dim: int,
        seed: int = 0,
        init_scale: float = 0.02,
        temperature: float = 1.0,
        normalize_pair_embeddings: bool = True,
        composition: str = "add",
    ) -> "CZSLBaseline":
        if n_attrs <= 0 or n_objs <= 0 or embedding_dim <= 0:
            raise ValueError("n_attrs, n_objs, embedding_dim must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        g = torch.Generator(device="cpu").manual_seed(int(seed))
        attr = torch.randn((int(n_attrs), int(embedding_dim)), generator=g, dtype=torch.float32) * float(init_scale)
        obj = torch.randn((int(n_objs), int(embedding_dim)), generator=g, dtype=torch.float32) * float(init_scale)

        composition = str(composition)
        if composition not in {"add", "gated_interaction"}:
            raise ValueError(f"Unsupported composition: {composition}")

        if composition == "gated_interaction":
            gate_attr = torch.zeros((int(embedding_dim),), dtype=torch.float32)
            gate_obj = torch.zeros((int(embedding_dim),), dtype=torch.float32)
            gate_bias = torch.zeros((int(embedding_dim),), dtype=torch.float32)
            interaction_scale = torch.zeros((int(embedding_dim),), dtype=torch.float32)
        else:
            gate_attr = None
            gate_obj = None
            gate_bias = None
            interaction_scale = None

        return cls(
            attr_embeddings=attr,
            obj_embeddings=obj,
            temperature=float(temperature),
            normalize_pair_embeddings=bool(normalize_pair_embeddings),
            composition=composition,
            gate_attr=gate_attr,
            gate_obj=gate_obj,
            gate_bias=gate_bias,
            interaction_scale=interaction_scale,
        )

    @property
    def embedding_dim(self) -> int:
        return int(self.attr_embeddings.shape[1])

    @property
    def device(self) -> torch.device:
        return self.attr_embeddings.device

    def compose(self, attr_ids: torch.Tensor, obj_ids: torch.Tensor) -> torch.Tensor:
        attr_ids_t = attr_ids.to(device=self.device, dtype=torch.long)
        obj_ids_t = obj_ids.to(device=self.device, dtype=torch.long)
        if tuple(attr_ids_t.shape) != tuple(obj_ids_t.shape):
            raise ValueError(
                f"attr_ids and obj_ids must match shape, got {tuple(attr_ids_t.shape)} vs {tuple(obj_ids_t.shape)}"
            )

        a = self.attr_embeddings[attr_ids_t]
        o = self.obj_embeddings[obj_ids_t]

        if self.composition == "add":
            u = a + o
        elif self.composition == "gated_interaction":
            if self.gate_attr is None or self.gate_obj is None or self.gate_bias is None or self.interaction_scale is None:
                raise RuntimeError("Missing parameters for composition='gated_interaction'")
            z = (a * self.gate_attr) + (o * self.gate_obj) + self.gate_bias
            z = torch.clamp(z, -60.0, 60.0)
            g = torch.sigmoid(z)
            fused = (g * a) + ((1.0 - g) * o)
            inter = self.interaction_scale * (a * o)
            u = fused + inter
        else:
            raise ValueError(f"Unsupported composition: {self.composition}")

        if self.normalize_pair_embeddings:
            u = F.normalize(u, dim=-1, eps=1e-12)
        return u

    def pair_embeddings(self, pair_attr_ids: torch.Tensor, pair_obj_ids: torch.Tensor) -> torch.Tensor:
        return self.compose(pair_attr_ids, pair_obj_ids)

    def logits(self, image_embeddings: torch.Tensor, pair_attr_ids: torch.Tensor, pair_obj_ids: torch.Tensor) -> torch.Tensor:
        x = image_embeddings.to(device=self.device, dtype=torch.float32)
        w = self.pair_embeddings(pair_attr_ids, pair_obj_ids)  # [P,D]
        return (x @ w.transpose(0, 1)) / float(self.temperature)

    def numpy_state_dict(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "attr_embeddings": self.attr_embeddings.detach().cpu().numpy().astype(np.float32, copy=False),
            "obj_embeddings": self.obj_embeddings.detach().cpu().numpy().astype(np.float32, copy=False),
            "temperature": float(self.temperature),
            "normalize_pair_embeddings": bool(self.normalize_pair_embeddings),
            "composition": str(self.composition),
        }
        if self.gate_attr is not None:
            state["gate_attr"] = self.gate_attr.detach().cpu().numpy().astype(np.float32, copy=False)
        if self.gate_obj is not None:
            state["gate_obj"] = self.gate_obj.detach().cpu().numpy().astype(np.float32, copy=False)
        if self.gate_bias is not None:
            state["gate_bias"] = self.gate_bias.detach().cpu().numpy().astype(np.float32, copy=False)
        if self.interaction_scale is not None:
            state["interaction_scale"] = self.interaction_scale.detach().cpu().numpy().astype(np.float32, copy=False)
        return state

    @classmethod
    def from_numpy_state_dict(cls, state: Dict[str, Any]) -> "CZSLBaseline":
        composition = str(state.get("composition", "add"))
        gate_attr = torch.as_tensor(state["gate_attr"], dtype=torch.float32) if "gate_attr" in state else None
        gate_obj = torch.as_tensor(state["gate_obj"], dtype=torch.float32) if "gate_obj" in state else None
        gate_bias = torch.as_tensor(state["gate_bias"], dtype=torch.float32) if "gate_bias" in state else None
        interaction_scale = (
            torch.as_tensor(state["interaction_scale"], dtype=torch.float32) if "interaction_scale" in state else None
        )
        return cls(
            attr_embeddings=torch.as_tensor(state["attr_embeddings"], dtype=torch.float32),
            obj_embeddings=torch.as_tensor(state["obj_embeddings"], dtype=torch.float32),
            temperature=float(state.get("temperature", 1.0)),
            normalize_pair_embeddings=bool(state.get("normalize_pair_embeddings", True)),
            composition=composition,
            gate_attr=gate_attr,
            gate_obj=gate_obj,
            gate_bias=gate_bias,
            interaction_scale=interaction_scale,
        )

    def save_npz(self, path: str) -> None:
        sd = self.numpy_state_dict()
        payload: Dict[str, Any] = {
            "attr_embeddings": sd["attr_embeddings"],
            "obj_embeddings": sd["obj_embeddings"],
            "temperature": np.asarray([sd["temperature"]], dtype=np.float32),
            "normalize_pair_embeddings": np.asarray([int(sd["normalize_pair_embeddings"])], dtype=np.int64),
            "composition": np.asarray([str(sd["composition"])], dtype="U32"),
        }
        for k in ("gate_attr", "gate_obj", "gate_bias", "interaction_scale"):
            if k in sd:
                payload[k] = sd[k]
        np.savez(path, **payload)

    @classmethod
    def load_npz(cls, path: str) -> "CZSLBaseline":
        data = np.load(path, allow_pickle=False)
        temperature = float(np.asarray(data["temperature"]).reshape(-1)[0])
        normalize_pair_embeddings = bool(int(np.asarray(data["normalize_pair_embeddings"]).reshape(-1)[0]))
        composition = "add"
        if "composition" in data:
            raw = np.asarray(data["composition"]).reshape(-1)[0]
            composition = str(raw)

        state: Dict[str, Any] = {
            "attr_embeddings": np.asarray(data["attr_embeddings"], dtype=np.float32),
            "obj_embeddings": np.asarray(data["obj_embeddings"], dtype=np.float32),
            "temperature": temperature,
            "normalize_pair_embeddings": normalize_pair_embeddings,
            "composition": composition,
        }
        for k in ("gate_attr", "gate_obj", "gate_bias", "interaction_scale"):
            if k in data:
                state[k] = np.asarray(data[k], dtype=np.float32)
        return cls.from_numpy_state_dict(state)

    def shapes(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return tuple(self.attr_embeddings.shape), tuple(self.obj_embeddings.shape)
