from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np

from tqdm import tqdm

Backend = Literal["hash", "clip"]

@dataclass(frozen=True)
class EmbedderSpec:
    backbone_name: str
    backend: Backend
    preprocess: str
    embedding_dim: int
    dtype: str = "float32"


class ImageEmbedder:
    spec: EmbedderSpec

    def embed_paths(self, image_paths: Sequence[Path], *, batch_size: int) -> Tuple[np.ndarray, int]:
        raise NotImplementedError


class HashImageEmbedder(ImageEmbedder):
    def __init__(self, *, embedding_dim: int = 512, dtype: str = "float32") -> None:
        self.spec = EmbedderSpec(
            backbone_name="clip_vit_b16",
            backend="hash",
            preprocess="raw_bytes_sha256_v1",
            embedding_dim=embedding_dim,
            dtype=dtype,
        )

    def _embed_bytes(self, payload: bytes) -> np.ndarray:
        digest = hashlib.sha256(payload).digest()  # 32 bytes
        raw = np.frombuffer(digest * ((self.spec.embedding_dim + 31) // 32), dtype=np.uint8)[: self.spec.embedding_dim]
        vec = (raw.astype(np.float32) / 127.5) - 1.0  # [-1, 1]
        return vec.astype(np.float32, copy=False)

    def embed_paths(self, image_paths: Sequence[Path], *, batch_size: int) -> Tuple[np.ndarray, int]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        out: List[np.ndarray] = []
        n_forward = 0
        for i in tqdm(range(0, len(image_paths), batch_size), desc="[extract_features] embedding images", unit="batch"):
            batch = image_paths[i : i + batch_size]
            n_forward += 1
            for p in batch:
                out.append(self._embed_bytes(p.read_bytes()))
        arr = np.stack(out, axis=0).astype(np.float32, copy=False)
        return arr, n_forward


class ClipB16Embedder(ImageEmbedder):
    def __init__(
        self,
        *,
        device: Optional[str] = None,
        pretrained: Optional[str] = "openai",
        seed: int = 0,
    ) -> None:
        self._device = device
        self._pretrained = pretrained
        self._seed = int(seed)

        # Lazy imports so the repo remains runnable without these deps when using the "hash" backend.
        try:
            import torch  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "clip backend requires torch. Install torch or use --backend hash."
            ) from e

        self._torch = torch

        device_str = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._torch_device = torch.device(device_str)

        model, preprocess, embedding_dim, backend_used, preprocess_desc = self._init_model_and_preprocess()
        self._model = model
        self._preprocess = preprocess

        self.spec = EmbedderSpec(
            backbone_name="clip_vit_b16",
            backend="clip",
            preprocess=preprocess_desc,
            embedding_dim=int(embedding_dim),
            dtype="float32",
        )

        self._backend_used = backend_used

    def _init_model_and_preprocess(self):
        torch = self._torch

        try:
            import open_clip  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "open_clip is required for --backend clip in this repo; install open_clip or use --backend hash."
            ) from e

        if self._pretrained is None or str(self._pretrained).lower() in {"none", "null", "random"}:
            torch.manual_seed(self._seed)
            pretrained = None
            pretrained_desc = "none"
        else:
            pretrained = str(self._pretrained)
            pretrained_desc = pretrained

        model_name = "ViT-B-16"
        print(f"[extract_features] initializing open_clip model {model_name} with pretrained={pretrained_desc}")
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name,
                pretrained=pretrained,
                device=str(self._torch_device),
                precision="fp32",
            )
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(
                "Failed to initialize open_clip model; if this is a pretrained download issue, "
                "either ensure weights are cached locally or pass --pretrained none."
            ) from e

        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        embedding_dim = int(getattr(getattr(model, "visual", None), "output_dim", 512))
        preprocess_desc = f"open_clip:{model_name}/{pretrained_desc}|preprocess_v1"
        return model, preprocess, embedding_dim, "open_clip", preprocess_desc

    def embed_paths(self, image_paths: Sequence[Path], *, batch_size: int) -> Tuple[np.ndarray, int]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        torch = self._torch
        try:
            from PIL import Image  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise RuntimeError("clip backend requires pillow (PIL).") from e

        out_batches: List[np.ndarray] = []
        n_forward = 0

        with torch.inference_mode():
            for i in tqdm(range(0, len(image_paths), batch_size), desc="[extract_features] embedding images", unit="batch"):
                batch_paths = image_paths[i : i + batch_size]
                images = []
                for p in batch_paths:
                    img = Image.open(p).convert("RGB")
                    images.append(self._preprocess(img))

                batch = torch.stack(images, dim=0).to(self._torch_device)
                n_forward += 1

                feats = self._model.encode_image(batch)
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                out_batches.append(feats.cpu().numpy())

        arr = np.concatenate(out_batches, axis=0).astype(np.float32, copy=False)
        return arr, n_forward


def create_embedder(
    backend: Backend,
    *,
    device: Optional[str] = None,
    pretrained: Optional[str] = None,
    seed: int = 0,
) -> ImageEmbedder:
    if backend == "hash":
        return HashImageEmbedder()
    if backend == "clip":
        return ClipB16Embedder(device=device, pretrained=pretrained or "openai", seed=seed)
    raise ValueError(f"Unsupported backend: {backend}")


def resolve_image_paths(images_root: Path, rel_paths: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for rel in rel_paths:
        p = images_root / rel
        paths.append(p)
    return paths
