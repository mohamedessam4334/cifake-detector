"""Gradio demo: upload an image -> REAL / FAKE + confidence + Grad-CAM heatmap.
Run from the project root:  python app/demo.py --run e1_cnn_seed42
Note: the model was trained on 32x32 CIFAKE images, so inputs are resized to 32x32."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
import matplotlib
import numpy as np
import torch
from PIL import Image

from src.fastdata import prep
from src.gradcam import gradcam
from src.models import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="e1_cnn_seed42")
args = ap.parse_args()
ck = torch.load(f"checkpoints/{args.run}.pt", map_location="cpu")
model = build_model(ck["model"], ck["img_size"], False)
model.load_state_dict(ck["state"])
model.eval()


def predict(img):
    small = Image.fromarray(img).convert("RGB").resize((32, 32))
    x = torch.from_numpy(np.array(small)).permute(2, 0, 1).unsqueeze(0)
    cam, p = gradcam(model, ck["model"], prep(x, ck["img_size"]))
    p = float(p[0])
    heat = matplotlib.colormaps["jet"](cam[0].numpy())[..., :3]
    overlay = 0.5 * np.asarray(small.resize((256, 256))) / 255 + 0.5 * np.asarray(
        Image.fromarray((heat * 255).astype(np.uint8)).resize((256, 256))) / 255
    return {"FAKE (AI-generated)": p, "REAL": 1 - p}, (overlay * 255).astype(np.uint8)


gr.Interface(predict, gr.Image(type="numpy", label="Upload an image"),
             [gr.Label(label="Prediction"), gr.Image(label="Grad-CAM")],
             title="Real vs AI-generated image detector (CIFAKE)").launch()
