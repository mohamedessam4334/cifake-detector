import argparse
import csv
import os
import time

import torch
import torch.nn as nn

from src.fastdata import batches, get_data, prep
from src.models import build_model


def evaluate_loader(model, x, y, img_size, bs=500):
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    tot_loss, correct = 0.0, 0
    with torch.no_grad():
        for xb, yb in batches(x, y, bs):
            out = model(prep(xb, img_size)).squeeze(1)
            tot_loss += loss_fn(out, yb.float()).item()
            correct += ((out > 0).long() == yb).sum().item()
    return tot_loss / len(x), correct / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["cnn", "resnet"], required=True)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--train_fraction", type=float, default=1.0)
    p.add_argument("--img_size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--run_name", required=True)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.lr is None:
        a.lr = 1e-3 if a.model == "cnn" else 1e-4
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)

    d = get_data(a.train_fraction, a.seed)
    xtr, ytr = d["train"]
    xva, yva = d["val"]
    model = build_model(a.model, a.img_size, a.pretrained)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    hist_path = f"results/metrics/{a.run_name}_history.csv"
    best = -1.0
    print(f"{a.run_name}: train={len(xtr)} val={len(xva)} model={a.model} lr={a.lr} img={a.img_size}", flush=True)
    with open(hist_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_acc", "seconds"])
        for ep in range(1, a.epochs + 1):
            model.train()
            t0, run, n = time.time(), 0.0, 0
            for xb, yb in batches(xtr, ytr, a.batch_size, shuffle=True, seed=a.seed + ep):
                out = model(prep(xb, a.img_size, train=True)).squeeze(1)
                loss = loss_fn(out, yb.float())
                opt.zero_grad()
                loss.backward()
                opt.step()
                run += loss.item() * len(xb)
                n += len(xb)
            vl, va = evaluate_loader(model, xva, yva, a.img_size)
            sec = time.time() - t0
            w.writerow([ep, f"{run/n:.4f}", f"{vl:.4f}", f"{va:.4f}", f"{sec:.0f}"])
            f.flush()
            print(f"ep {ep}/{a.epochs} train_loss {run/n:.4f} val_loss {vl:.4f} val_acc {va:.4f} ({sec:.0f}s)", flush=True)
            if va > best:
                best = va
                torch.save({"model": a.model, "img_size": a.img_size, "pretrained": a.pretrained,
                            "state": model.state_dict()}, f"checkpoints/{a.run_name}.pt")
    print(f"best val_acc {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
