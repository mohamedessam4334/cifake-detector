import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.fastdata import batches, get_data, prep
from src.models import build_model

NAMES = ["REAL", "FAKE"]


def metrics(y, pred, score=None):
    m = {"accuracy": accuracy_score(y, pred),
         "precision": precision_score(y, pred, zero_division=0),
         "recall": recall_score(y, pred, zero_division=0),
         "f1": f1_score(y, pred, zero_division=0),
         "confusion_matrix": confusion_matrix(y, pred).tolist()}
    if score is not None:
        m["roc_auc"] = roc_auc_score(y, score)
    return m


def predict(run_name, x, y):
    ck = torch.load(f"checkpoints/{run_name}.pt", map_location="cpu")
    model = build_model(ck["model"], ck["img_size"], False)
    model.load_state_dict(ck["state"])
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in batches(x, y, 500):
            probs.append(torch.sigmoid(model(prep(xb, ck["img_size"])).squeeze(1)))
    return torch.cat(probs).numpy()


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center",
                    color="white" if cm[i][j] > np.max(cm) / 2 else "black")
    ax.set_xticks([0, 1], NAMES); ax.set_yticks([0, 1], NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def example_grid(x, y, probs, path, title):
    pred = (probs > 0.5).astype(int)
    yy = y.numpy()
    ok = np.where(pred == yy)[0][:8]
    bad = np.where(pred != yy)[0][:8]
    fig, axes = plt.subplots(2, 8, figsize=(16, 5.8))
    for row, idxs, lab in ((0, ok, "correct"), (1, bad, "wrong")):
        for c in range(8):
            ax = axes[row][c]; ax.axis("off")
            if c < len(idxs):
                i = idxs[c]
                ax.imshow(x[i].permute(1, 2, 0).numpy())
                conf = probs[i] if pred[i] == 1 else 1 - probs[i]
                ax.set_title(f"true {NAMES[yy[i]]}\npred {NAMES[pred[i]]} ({conf:.2f})", fontsize=8)
    fig.suptitle(f"{title}: top row correct, bottom row misclassified", fontsize=10)
    plt.tight_layout(h_pad=2.5); plt.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run names (checkpoints/<name>.pt)")
    ap.add_argument("--labels", nargs="+", help="display names, same order as --runs")
    ap.add_argument("--summary", default="results/metrics/summary.csv")
    ap.add_argument("--figures", action="store_true", help="save confusion matrix + example grid")
    a = ap.parse_args()
    labels = a.labels or a.runs

    x, y = get_data(1.0)["test"]
    rng = np.random.RandomState(42)
    rows = []
    rand_pred = rng.randint(0, 2, len(y))
    rm = metrics(y.numpy(), rand_pred, rng.rand(len(y)))
    rows.append(("random_guess", rm))
    maj = metrics(y.numpy(), np.zeros(len(y), dtype=int))
    rows.append(("majority_class", maj))
    for run, lab in zip(a.runs, labels):
        probs = predict(run, x, y)
        m = metrics(y.numpy(), (probs > 0.5).astype(int), probs)
        rows.append((lab, m))
        with open(f"results/metrics/{run}_test.json", "w") as f:
            json.dump(m, f, indent=2)
        if a.figures:
            plot_cm(m["confusion_matrix"], lab, f"results/figures/cm_{run}.png")
            example_grid(x, y, probs, f"results/figures/examples_{run}.png", lab)
    df = pd.DataFrame([{"method": n, **{k: v for k, v in m.items() if k != "confusion_matrix"}} for n, m in rows])
    df.to_csv(a.summary, index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
