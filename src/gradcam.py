"""Minimal Grad-CAM (Selvaraju et al.) for the 1-logit models; no extra deps."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.fastdata import get_data, prep
from src.models import build_model

NAMES = ["REAL", "FAKE"]


def target_layer(model, kind):
    return model.features[3] if kind == "cnn" else model.layer2[-1]  # CNN: last conv. ResNet: layer2 (4x4 map at 32px; layer4 is 1x1 and degenerate)


def gradcam(model, kind, xb):
    acts, grads = {}, {}
    layer = target_layer(model, kind)
    h1 = layer.register_forward_hook(lambda m, i, o: acts.update(a=o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(g=go[0]))
    xb = xb.clone().requires_grad_(True)
    out = model(xb).squeeze(1)
    # explain the predicted class: logit for FAKE, or its negation for REAL
    sign = torch.where(out > 0, 1.0, -1.0)
    (out * sign).sum().backward()
    h1.remove(); h2.remove()
    w = grads["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * acts["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=xb.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.detach(), torch.sigmoid(out).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    ck = torch.load(f"checkpoints/{a.run}.pt", map_location="cpu")
    model = build_model(ck["model"], ck["img_size"], False)
    model.load_state_dict(ck["state"]); model.eval()
    x, y = get_data(1.0)["test"]
    sub = torch.arange(0, 2000)  # first 2000 test images (1000 per class would be unordered; use stride)
    sub = torch.cat([torch.arange(0, 600), torch.arange(10000, 10600)])
    xs, ys = x[sub], y[sub]
    cams, probs = [], []
    for i in range(0, len(xs), 200):
        c, p = gradcam(model, ck["model"], prep(xs[i:i + 200], ck["img_size"]))
        cams.append(c); probs.append(p)
    cams, probs = torch.cat(cams), torch.cat(probs)
    pred = (probs > 0.5).long()
    groups = [("correct REAL", (ys == 0) & (pred == 0)), ("correct FAKE", (ys == 1) & (pred == 1)),
              ("missed (wrong)", ys != pred)]
    fig, axes = plt.subplots(2 * len(groups), a.n, figsize=(2 * a.n, 4.1 * len(groups)))
    for g, (name, mask) in enumerate(groups):
        idx = torch.where(mask)[0][: a.n]
        for c in range(a.n):
            ax0, ax1 = axes[2 * g][c], axes[2 * g + 1][c]
            ax0.axis("off"); ax1.axis("off")
            if c < len(idx):
                i = idx[c].item()
                img = xs[i].permute(1, 2, 0).numpy()
                ax0.imshow(img)
                conf = probs[i] if pred[i] == 1 else 1 - probs[i]
                ax0.set_title(f"{name}\nT:{NAMES[ys[i]]} P:{NAMES[pred[i]]} {conf:.2f}", fontsize=7)
                ax1.imshow(img); ax1.imshow(cams[i].numpy(), cmap="jet", alpha=0.5)
    fig.suptitle(f"Grad-CAM: {a.label or a.run}", fontsize=11)
    plt.tight_layout()
    plt.savefig(f"results/figures/gradcam_{a.run}.png", dpi=130)
    print("saved", f"results/figures/gradcam_{a.run}.png")


if __name__ == "__main__":
    main()
