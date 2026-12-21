"""Builds experiment figures/tables from results/metrics (no retraining)."""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

M, F = "results/metrics", "results/figures"


def best_val(run):
    return pd.read_csv(f"{M}/{run}_history.csv").val_acc.max()


def test_acc(run):
    p = f"{M}/{run}_test.json"
    return json.load(open(p))["accuracy"] if os.path.exists(p) else np.nan


def curves(runs, labels, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for r, l in zip(runs, labels):
        h = pd.read_csv(f"{M}/{r}_history.csv")
        ax[0].plot(h.epoch, h.train_loss, label=l); ax[1].plot(h.epoch, h.val_acc, label=l)
    ax[0].set_title("Train loss"); ax[1].set_title("Validation accuracy")
    for a in ax: a.set_xlabel("epoch"); a.legend(fontsize=7)
    fig.suptitle(title, fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close(fig)


def main():
    os.makedirs(F, exist_ok=True)
    rows = []
    # E2 learning rate
    lrs = ["1e-5", "1e-4", "1e-3"]
    v = [best_val(f"e2_resnet_lr{l}") for l in lrs]
    plt.figure(figsize=(4, 3)); plt.bar(lrs, v, color="#4C78A8")
    for i, x in enumerate(v): plt.text(i, x + .005, f"{x:.3f}", ha="center", fontsize=8)
    plt.ylim(0.7, 1.0); plt.xlabel("learning rate"); plt.ylabel("best val accuracy")
    plt.title("E2: LR (ResNet-18, 25% data, 4 ep)", fontsize=9); plt.tight_layout()
    plt.savefig(f"{F}/e2_lr.png", dpi=150); plt.close()
    curves([f"e2_resnet_lr{l}" for l in lrs], [f"lr={l}" for l in lrs], "E2 training curves", f"{F}/e2_curves.png")
    rows += [("E2", f"ResNet-18 lr={l}", x) for l, x in zip(lrs, v)]
    # E4 input size
    v4 = [best_val("e4_resnet_img32"), best_val("e4_resnet_img64")]
    plt.figure(figsize=(3.4, 3)); plt.bar(["32 px", "64 px"], v4, color="#F58518")
    for i, x in enumerate(v4): plt.text(i, x + .003, f"{x:.3f}", ha="center", fontsize=8)
    plt.ylim(0.85, 0.95); plt.ylabel("best val accuracy"); plt.title("E4: input size", fontsize=9)
    plt.tight_layout(); plt.savefig(f"{F}/e4_size.png", dpi=150); plt.close()
    rows += [("E4", "ResNet-18 32px", v4[0]), ("E4", "ResNet-18 64px", v4[1])]
    # E3 training size (test accuracy of the best-val checkpoint)
    fr = [0.1, 0.25, 0.5, 1.0]
    plt.figure(figsize=(4.4, 3.2))
    for name, key, full in (("CNN (paper)", "cnn", "e1_cnn_seed42"), ("ResNet-18", "resnet", "e1_resnet_seed42")):
        ys = [test_acc(f"e3_{key}_frac{f}") for f in fr[:-1]] + [test_acc(full)]
        plt.plot([int(100 * f) for f in fr], ys, marker="o", label=name)
        rows += [("E3", f"{name} {int(100*f)}% data (test acc)", y) for f, y in zip(fr, ys)]
    plt.xlabel("% of training data"); plt.ylabel("test accuracy"); plt.legend(); plt.title("E3: training-set size", fontsize=9)
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{F}/e3_size.png", dpi=150); plt.close()
    # E1 curves
    curves(["e1_cnn_seed42", "e1_resnet_seed42"], ["CNN (paper)", "ResNet-18"], "E1 training curves", f"{F}/e1_curves.png")
    # E1 seeds
    accs = [test_acc(f"e1_cnn_seed{s}") for s in (42, 43, 44)]
    rows.append(("E1", "CNN test acc, mean over 3 seeds", float(np.mean(accs))))
    rows.append(("E1", "CNN test acc, std over 3 seeds", float(np.std(accs))))
    pd.DataFrame(rows, columns=["experiment", "setting", "value"]).to_csv(f"{M}/experiments_summary.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rows, columns=["experiment", "setting", "value"]).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
