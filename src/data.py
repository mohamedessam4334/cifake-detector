import argparse
import os
import random
import shutil

import kagglehub
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATASET_ID = "birdy654/cifake-real-and-ai-generated-synthetic-images"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["REAL", "FAKE"]


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CifakeDataset(datasets.ImageFolder):
    """ImageFolder dataset enforcing REAL=0 and FAKE=1."""

    def find_classes(self, directory):
        return CLASS_NAMES, {"REAL": 0, "FAKE": 1}


def _find_split_root(root):
    for dirpath, dirnames, _ in os.walk(root):
        if "train" in dirnames and "test" in dirnames:
            return dirpath
    raise FileNotFoundError(f"Could not find train/ and test/ inside {root}")


def ensure_data(data_dir="data"):
    """Download CIFAKE via kagglehub into data_dir if data_dir does not exist."""
    train_dir = os.path.join(data_dir, "train")
    test_dir = os.path.join(data_dir, "test")
    if os.path.exists(data_dir):
        if os.path.isdir(train_dir) and os.path.isdir(test_dir):
            return data_dir
        if os.listdir(data_dir):
            raise FileExistsError(
                f"'{data_dir}' exists without train/ and test/ subdirectories."
            )

    cached_path = kagglehub.dataset_download(DATASET_ID)
    split_root = _find_split_root(cached_path)
    os.makedirs(data_dir, exist_ok=True)
    for split in ("train", "test"):
        shutil.copytree(
            os.path.join(split_root, split),
            os.path.join(data_dir, split),
            dirs_exist_ok=True,
        )
    return data_dir


def get_transforms(img_size=32):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf


def get_loaders(batch_size, train_fraction=1.0, img_size=32, seed=42, data_dir="data"):
    """Return train, val, and test DataLoaders with a fixed 90/10 train/val split."""
    set_seed(seed)
    ensure_data(data_dir)
    train_tf, eval_tf = get_transforms(img_size)

    train_full = CifakeDataset(os.path.join(data_dir, "train"), transform=train_tf)
    val_full = CifakeDataset(os.path.join(data_dir, "train"), transform=eval_tf)
    test_ds = CifakeDataset(os.path.join(data_dir, "test"), transform=eval_tf)

    gen = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_full), generator=gen).tolist()
    val_size = int(0.1 * len(indices))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    if train_fraction < 1.0:
        keep = max(1, int(len(train_idx) * train_fraction))
        train_idx = train_idx[:keep]

    train_ds = Subset(train_full, train_idx)
    val_ds = Subset(val_full, val_idx)

    num_workers = 0 if os.name == "nt" else 2
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


def check_data(data_dir="data"):
    ensure_data(data_dir)
    for split in ("train", "test"):
        ds = CifakeDataset(os.path.join(data_dir, split))
        real_count = sum(1 for t in ds.targets if t == 0)
        fake_count = sum(1 for t in ds.targets if t == 1)
        print(f"{split}: REAL={real_count}, FAKE={fake_count}, total={len(ds)} (classes={ds.class_to_idx})")


def save_sample_grid(batch_size=128, train_fraction=1.0, img_size=32, seed=42, data_dir="data", out_path="results/figures/samples.png"):
    train_loader, _, _ = get_loaders(
        batch_size=batch_size,
        train_fraction=train_fraction,
        img_size=img_size,
        seed=seed,
        data_dir=data_dir,
    )
    images, labels = next(iter(train_loader))
    print(f"Batch shape: images={tuple(images.shape)}, labels={tuple(labels.shape)}")

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    n_show = min(16, images.size(0))

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n_show:
            img = (images[i] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_title(CLASS_NAMES[int(labels[i])])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample grid to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="CIFAKE data download and pipeline")
    parser.add_argument("--check", action="store_true", help="Download if needed and print class counts")
    parser.add_argument("--samples", action="store_true", help="Print one batch shape and save 4x4 sample grid")
    parser.add_argument("--img_size", type=int, default=32, help="Image resize dimension (e.g. 32 or 64)")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--train_fraction", type=float, default=1.0, help="Fraction of training split to use")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data_dir", type=str, default="data", help="Dataset directory")
    args = parser.parse_args()

    if not args.check and not args.samples:
        parser.print_help()
        return
    if args.check:
        check_data(args.data_dir)
    if args.samples:
        save_sample_grid(
            batch_size=args.batch_size,
            train_fraction=args.train_fraction,
            img_size=args.img_size,
            seed=args.seed,
            data_dir=args.data_dir,
        )


if __name__ == "__main__":
    main()
