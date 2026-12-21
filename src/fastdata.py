"""Fast in-memory CIFAKE loader (CPU-friendly).

Decodes the PNGs once into a uint8 cache (data/cache_{train,test}.npz) and then
serves batches straight from tensors. Uses the same label convention (REAL=0,
FAKE=1) and the same seeded 90/10 train/val split as src/data.py.
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


def _build_split(data_dir, split):
    xs, ys = [], []
    for label, cls in enumerate(["REAL", "FAKE"]):
        folder = os.path.join(data_dir, split, cls)
        for name in sorted(os.listdir(folder)):
            img = Image.open(os.path.join(folder, name)).convert("RGB")
            if img.size != (32, 32):
                img = img.resize((32, 32))
            xs.append(np.asarray(img, dtype=np.uint8))
            ys.append(label)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def load_split(split, data_dir="data"):
    cache = os.path.join(data_dir, f"cache_{split}.npz")
    if not os.path.exists(cache):
        print(f"Building cache for {split} ...")
        x, y = _build_split(data_dir, split)
        np.savez(cache, x=x, y=y)
    d = np.load(cache)
    x = torch.from_numpy(d["x"]).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
    return x, torch.from_numpy(d["y"])


def get_data(train_fraction=1.0, seed=42, data_dir="data"):
    """Returns dict of (x uint8, y) for train / val / test."""
    x, y = load_split("train", data_dir)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(x), generator=gen)
    n_val = int(0.1 * len(x))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    if train_fraction < 1.0:
        train_idx = train_idx[: max(1, int(len(train_idx) * train_fraction))]
    xt, yt = load_split("test", data_dir)
    return {
        "train": (x[train_idx], y[train_idx]),
        "val": (x[val_idx], y[val_idx]),
        "test": (xt, yt),
    }


def prep(xb, img_size=32, train=False):
    """uint8 batch -> normalized float batch (optional flip augmentation, resize)."""
    xb = xb.float() / 255.0
    if train:
        flip = torch.rand(xb.size(0)) < 0.5
        xb = torch.where(flip.view(-1, 1, 1, 1), xb.flip(3), xb)
    if img_size != 32:
        xb = F.interpolate(xb, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return (xb - MEAN) / STD


def batches(x, y, batch_size, shuffle=False, seed=0):
    n = len(x)
    if shuffle:
        g = torch.Generator().manual_seed(seed)
        order = torch.randperm(n, generator=g)
    else:
        order = torch.arange(n)
    for i in range(0, n, batch_size):
        j = order[i : i + batch_size]
        yield x[j], y[j]


if __name__ == "__main__":
    # Build the uint8 caches once:  python -m src.fastdata
    for s in ("train", "test"):
        xx, yy = load_split(s)
        print(s, tuple(xx.shape), int(yy.sum()), "FAKE")
