#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
env_cluster_screening.py

Purpose:
  For each dataset manifest and each backbone (CLIP / DINOv2):
    1) Sample N images
    2) Extract frozen embeddings
    3) PCA -> KMeans to form environment clusters C
    4) Sanity checks:
       - Cluster grids (visual inspection)
       - Probe predictability: Acc(obj|c), Acc(attr|c)
       - Coverage: how many env clusters per (attr,obj) pair

Input:
  A CSV manifest per dataset with columns:
    image_path, attr, obj

Examples:
  python env_cluster_screening.py \
    --datasets zappos=/data/zappos/manifest.csv mit=/data/mit_states/manifest.csv \
    --out_dir ./screening_out \
    --n_samples 5000 \
    --backbones clip dinov2 \
    --k_list 10 15 \
    --pca_dim 128 \
    --batch_size 64

Notes:
  - CLIP uses open_clip (pip install open_clip_torch)
  - DINOv2 uses torch.hub load (requires internet on first run to cache weights)
    You can swap to local weights later if needed.
"""

import argparse
import json
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import warnings
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------------
# Utilities
# -----------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def read_image_rgb(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    return img

def save_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def make_grid_image(image_paths: List[str], grid_w: int, grid_h: int, tile: int = 224) -> Image.Image:
    # Creates a grid image (grid_w x grid_h) from a list of image paths.
    canvas = Image.new("RGB", (grid_w * tile, grid_h * tile), (255, 255, 255))
    for idx in range(min(len(image_paths), grid_w * grid_h)):
        r = idx // grid_w
        c = idx % grid_w
        try:
            img = read_image_rgb(image_paths[idx]).resize((tile, tile))
        except Exception:
            img = Image.new("RGB", (tile, tile), (200, 200, 200))
        canvas.paste(img, (c * tile, r * tile))
    return canvas


# -----------------------------
# Dataset
# -----------------------------

class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_root: Optional[str] = None):
        self.df = df.reset_index(drop=True)
        self.image_root = image_root

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = str(row["image_path"])
        if self.image_root and not os.path.isabs(path):
            path = os.path.join(self.image_root, path)
        return {
            "image_path": path,
            "attr": row["attr"],
            "obj": row["obj"],
        }


# -----------------------------
# Backbones
# -----------------------------

@dataclass
class BackboneSpec:
    name: str
    embed_dim: int

class ClipEmbedder(nn.Module):
    def __init__(self, model_name: str = "ViT-B-16", pretrained: str = "openai", device: str = "cuda"):
        super().__init__()
        try:
            import open_clip
        except ImportError as e:
            raise RuntimeError("Missing dependency: open_clip_torch. Install: pip install open_clip_torch") from e

        self.open_clip = open_clip
        self.device = device
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        model.eval()
        self.model = model.to(device)
        self.preprocess = preprocess

        # Try to infer embedding dim
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224).to(device)
            z = self.model.encode_image(dummy)
        self.embed_dim = int(z.shape[-1])

    @torch.no_grad()
    def forward(self, pil_images: List[Image.Image]) -> torch.Tensor:
        # returns (B, D) normalized embeddings
        batch = torch.stack([self.preprocess(im) for im in pil_images], dim=0).to(self.device)
        z = self.model.encode_image(batch)
        z = z / (z.norm(dim=-1, keepdim=True) + 1e-12)
        return z

class DinoV2Embedder(nn.Module):
    def __init__(self, variant: str = "dinov2_vits14", device: str = "cuda"):
        """
        variant options (common):
          - dinov2_vits14
          - dinov2_vitb14
          - dinov2_vitl14
        """
        super().__init__()
        self.device = device
        # torch.hub will download on first use; assumes internet/cache available.
        self.model = torch.hub.load("facebookresearch/dinov2", variant)
        self.model.eval().to(device)

        # DINOv2 expects images normalized like ImageNet in many recipes; we do standard.
        from torchvision import transforms
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224).to(device)
            z = self.model(dummy)
        self.embed_dim = int(z.shape[-1])

    @torch.no_grad()
    def forward(self, pil_images: List[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(im) for im in pil_images], dim=0).to(self.device)
        z = self.model(batch)
        z = z / (z.norm(dim=-1, keepdim=True) + 1e-12)
        return z


# -----------------------------
# Embedding extraction
# -----------------------------

def manifest_collate(batch):
    paths = [b["image_path"] for b in batch]
    attrs = [b["attr"] for b in batch]
    objs = [b["obj"] for b in batch]
    imgs = [read_image_rgb(p) for p in paths]
    return imgs, paths, np.array(attrs, dtype=object), np.array(objs, dtype=object)

def extract_embeddings(
    df: pd.DataFrame,
    embedder: nn.Module,
    image_root: Optional[str],
    batch_size: int,
    num_workers: int,
    device: str
) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
    """
    Returns:
      X: (N, D) float32
      paths: list[str]
      attr: (N,) object
      obj: (N,) object
    """
    ds = ManifestDataset(df, image_root=image_root)
    # We load PIL in collate for batch efficiency; collate_fn must be picklable for num_workers>0.
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=manifest_collate,
    )

    all_z = []
    all_paths = []
    all_attr = []
    all_obj = []

    for imgs, paths, attrs, objs in tqdm(dl, desc="Extracting embeddings", unit="batch"):
        z = embedder(imgs)  # (B,D) torch
        all_z.append(z.detach().cpu().float().numpy())
        all_paths.extend(paths)
        all_attr.append(attrs)
        all_obj.append(objs)

    X = np.concatenate(all_z, axis=0).astype(np.float32)
    A = np.concatenate(all_attr, axis=0)
    O = np.concatenate(all_obj, axis=0)
    return X, all_paths, A, O


# -----------------------------
# Diagnostics
# -----------------------------

def cluster_env(X: np.ndarray, pca_dim: int, k: int, seed: int) -> Tuple[np.ndarray, dict]:
    pca = PCA(n_components=min(pca_dim, X.shape[1]), random_state=seed)
    Xp = pca.fit_transform(X)
    km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    c = km.fit_predict(Xp)
    info = {
        "pca_explained_variance_sum": float(np.sum(pca.explained_variance_ratio_)),
        "k": int(k),
        "pca_dim": int(Xp.shape[1]),
    }
    return c.astype(int), info

def probe_accuracy_from_c(c: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """
    Probe predicting labels from env cluster id c.
    Uses simple one-hot(c) -> LogisticRegression
    """
    # Encode c as one-hot
    K = int(np.max(c)) + 1
    Xc = np.eye(K, dtype=np.float32)[c]  # (N,K)

    # Map labels to integers
    uniq = sorted(set(labels.tolist()))
    lab2i = {lab: i for i, lab in enumerate(uniq)}
    y = np.array([lab2i[v] for v in labels], dtype=np.int64)

    if len(np.unique(y)) < 2:
        return float("nan")

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            Xc, y, test_size=0.2, random_state=seed, stratify=y
        )
    except ValueError as e:
        warnings.warn(
            f"Probe split not stratifiable ({e}); falling back to unstratified split.",
            RuntimeWarning,
        )
        X_train, X_test, y_train, y_test = train_test_split(
            Xc, y, test_size=0.2, random_state=seed, stratify=None
        )

    if len(np.unique(y_train)) < 2:
        return float("nan")

    clf = LogisticRegression(max_iter=2000, n_jobs=1)
    try:
        clf.fit(X_train, y_train)
    except ValueError:
        return float("nan")

    pred = clf.predict(X_test)
    return float(accuracy_score(y_test, pred))

def pair_env_coverage(c: np.ndarray, A: np.ndarray, O: np.ndarray) -> pd.DataFrame:
    """
    Returns a dataframe with columns:
      attr, obj, n_env, n_samples
    """
    from collections import defaultdict
    env_sets = defaultdict(set)
    counts = defaultdict(int)
    for ci, a, o in zip(c.tolist(), A.tolist(), O.tolist()):
        key = (a, o)
        env_sets[key].add(ci)
        counts[key] += 1
    rows = []
    for (a, o), s in env_sets.items():
        rows.append({"attr": a, "obj": o, "n_env": len(s), "n_samples": counts[(a, o)]})
    return pd.DataFrame(rows)

def save_cluster_grids(paths: List[str], c: np.ndarray, out_dir: str, per_cluster: int = 25, tile: int = 224) -> None:
    """
    Saves one grid per cluster, sampling up to per_cluster images.
    """
    ensure_dir(out_dir)
    K = int(np.max(c)) + 1
    rng = random.Random(0)

    for k in range(K):
        idxs = [i for i, ci in enumerate(c.tolist()) if ci == k]
        if len(idxs) == 0:
            continue
        rng.shuffle(idxs)
        chosen = [paths[i] for i in idxs[:per_cluster]]
        # make a square-ish grid
        gw = int(np.ceil(np.sqrt(len(chosen))))
        gh = int(np.ceil(len(chosen) / gw))
        grid = make_grid_image(chosen, grid_w=gw, grid_h=gh, tile=tile)
        grid.save(os.path.join(out_dir, f"cluster_{k:02d}_n{len(idxs)}.jpg"), quality=90)


# -----------------------------
# Main
# -----------------------------

def parse_datasets(items: List[str]) -> Dict[str, str]:
    """
    Parses ["name=path", ...] into dict
    """
    out = {}
    for it in items:
        if "=" not in it:
            raise ValueError(f"Invalid dataset spec '{it}'. Use name=manifest.csv")
        name, path = it.split("=", 1)
        out[name.strip()] = path.strip()
    return out

def load_manifest(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"image_path", "attr", "obj"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {path} missing columns: {missing}. Required: {required}")
    return df

def sample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    return df.sample(n=n, random_state=seed).reset_index(drop=True)

def build_embedder(backbone: str, device: str) -> Tuple[nn.Module, BackboneSpec]:
    if backbone == "clip":
        emb = ClipEmbedder(model_name="ViT-B-16", pretrained="openai", device=device)
        return emb, BackboneSpec(name="clip_ViT-B-16_openai", embed_dim=emb.embed_dim)
    elif backbone == "dinov2":
        emb = DinoV2Embedder(variant="dinov2_vits14", device=device)
        return emb, BackboneSpec(name="dinov2_vits14", embed_dim=emb.embed_dim)
    else:
        raise ValueError(f"Unknown backbone: {backbone}. Use clip or dinov2.")

def main(args):
    set_seed(args.seed)
    ensure_dir(args.out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    datasets = parse_datasets(args.datasets)
    image_roots = parse_datasets(args.image_roots)

    all_summaries = []

    for dname, manifest_path in datasets.items():

        image_root = image_roots.get(dname, None)

        print(f"\n=== Dataset: {dname} ===") 
        print("Loading manifest:", manifest_path)   

        df0 = load_manifest(manifest_path)
        df = sample_df(df0, args.n_samples, args.seed)

        d_out = os.path.join(args.out_dir, dname)
        ensure_dir(d_out)

        # Save sampled manifest for reproducibility
        df.to_csv(os.path.join(d_out, "sampled_manifest.csv"), index=False)

        for backbone in args.backbones:
            print(f"[{dname}] backbone={backbone} extracting embeddings for N={len(df)} on {device} ...")
            emb_out = os.path.join(d_out, backbone)
            ensure_dir(emb_out)
            embedder, spec = build_embedder(backbone, device)

            emb_file = os.path.join(emb_out, "embeddings.npy")
            if os.path.exists(emb_file):
                print("  Embeddings exist; skipping extraction.")
                X = np.load(emb_file)
                index_df = pd.read_csv(os.path.join(emb_out, "index.csv"))
                paths = index_df["image_path"].astype(str).tolist()
                A = index_df["attr"].to_numpy(dtype=object)
                O = index_df["obj"].to_numpy(dtype=object)
            else:
                X, paths, A, O = extract_embeddings(
                    df=df,
                    embedder=embedder,
                    image_root=image_root,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    device=device
                )
                np.save(os.path.join(emb_out, "embeddings.npy"), X)
                pd.DataFrame({"image_path": paths, "attr": A, "obj": O}).to_csv(os.path.join(emb_out, "index.csv"), index=False)

            for k in args.k_list:
                run_id = f"k{k}_pca{args.pca_dim}"
                r_out = os.path.join(emb_out, run_id)
                ensure_dir(r_out)

                c, info = cluster_env(X, pca_dim=args.pca_dim, k=k, seed=args.seed)
                np.save(os.path.join(r_out, "env_ids.npy"), c)

                # Probes: how much semantics leaks through env id?
                acc_obj = probe_accuracy_from_c(c, O, seed=args.seed)
                acc_attr = probe_accuracy_from_c(c, A, seed=args.seed)

                cov = pair_env_coverage(c, A, O)
                cov.to_csv(os.path.join(r_out, "pair_env_coverage.csv"), index=False)

                cov_summary = {
                    "pairs_total": int(len(cov)),
                    "n_env_mean": float(cov["n_env"].mean()),
                    "n_env_median": float(cov["n_env"].median()),
                    "n_env_p10": float(cov["n_env"].quantile(0.10)),
                    "n_env_p90": float(cov["n_env"].quantile(0.90)),
                    "n_env_ge_2_frac": float((cov["n_env"] >= 2).mean()),
                    "n_env_ge_3_frac": float((cov["n_env"] >= 3).mean()),
                }

                summary = {
                    "dataset": dname,
                    "manifest": manifest_path,
                    "backbone": spec.name,
                    "embed_dim": spec.embed_dim,
                    "n_samples": int(len(df)),
                    "device": device,
                    "seed": int(args.seed),
                    "k": int(k),
                    "pca_dim": int(info["pca_dim"]),
                    "pca_explained_variance_sum": info["pca_explained_variance_sum"],
                    "probe_acc_obj_from_c": acc_obj,
                    "probe_acc_attr_from_c": acc_attr,
                    **{f"coverage_{kk}": vv for kk, vv in cov_summary.items()},
                }

                save_json(os.path.join(r_out, "summary.json"), summary)

                if args.cluster_grids:
                    grids_out = os.path.join(r_out, "cluster_grids")
                    save_cluster_grids(paths, c, grids_out, per_cluster=args.per_cluster, tile=224)

                all_summaries.append(summary)
                print(f"  [{dname} | {spec.name} | k={k}] "
                      f"Acc(obj|c)={acc_obj:.3f} Acc(attr|c)={acc_attr:.3f} "
                      f"cov_ge2={cov_summary['n_env_ge_2_frac']:.3f} pca_var={info['pca_explained_variance_sum']:.3f}")

    # Save overall summary table
    out_csv = os.path.join(args.out_dir, "screening_summary.csv")
    out_json = os.path.join(args.out_dir, "screening_summary.json")
    pd.DataFrame(all_summaries).to_csv(out_csv, index=False)
    save_json(out_json, {"runs": all_summaries})

    print(f"\nSaved: {out_csv}")
    print(f"Saved: {out_json}")
    print("Done. Humans can now argue with evidence instead of vibes.")

if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    help="Dataset specs: name=manifest.csv name2=manifest2.csv")
    ap.add_argument("--image_roots", nargs="+",
                    help="Optional root folder prepended to relative image_path entries.")
    ap.add_argument("--out_dir", default="./env_screening_out")
    ap.add_argument("--n_samples", type=int, default=5000)
    ap.add_argument("--backbones", nargs="+", default=["clip", "dinov2"], choices=["clip", "dinov2"])
    ap.add_argument("--k_list", nargs="+", type=int, default=[10, 15])
    ap.add_argument("--pca_dim", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cluster_grids", action="store_true", help="Save per-cluster image grids.")
    ap.add_argument("--per_cluster", type=int, default=25)
    args = ap.parse_args()

    args.datasets = [
        "mit=data/mit-states/mit_manifest.csv",
    ]
    args.image_roots = [
        "mit=data/mit-states/images",
    ]

    main(args)
