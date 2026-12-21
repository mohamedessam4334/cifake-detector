"""Classify every image in a folder (jpg/png/...) and print/save a table.
Usage:  python -m src.predict_folder my_photos --run e1_cnn_seed42
Photos are center-cropped to a square and bilinear-shrunk to 32x32 (as in app/demo.py)."""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image, ImageOps

from src.fastdata import prep
from src.models import build_model

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--run", default="e1_cnn_seed42")
a = ap.parse_args()
ck = torch.load(f"checkpoints/{a.run}.pt", map_location="cpu")
model = build_model(ck["model"], ck["img_size"], False)
model.load_state_dict(ck["state"]); model.eval()

rows = []
for name in sorted(os.listdir(a.folder)):
    if not name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
        continue
    img = ImageOps.exif_transpose(Image.open(os.path.join(a.folder, name))).convert("RGB")
    small = ImageOps.fit(img, (32, 32), Image.BILINEAR)
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        p = torch.sigmoid(model(prep(x, ck["img_size"])).squeeze()).item()
    rows.append((name, "FAKE" if p > 0.5 else "REAL", p))
    print(f"{name:40s} {rows[-1][1]}   P(fake)={p:.2f}")
if rows:
    with open("results/metrics/own_photos.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "prediction", "p_fake"]); w.writerows(rows)
    n_fake = sum(r[1] == "FAKE" for r in rows)
    print(f"\n{len(rows)} images: {n_fake} predicted FAKE, {len(rows)-n_fake} predicted REAL  (saved results/metrics/own_photos.csv)")
