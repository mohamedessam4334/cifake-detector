# Fake vs Real image detection on CIFAKE (CSE 429 final project)

Detects whether a 32x32 image is **real** or **AI-generated** (Stable Diffusion) and gives a confidence score.
Models: the CIFAKE paper's small CNN, and ResNet-18; plus random / majority baselines and Grad-CAM.
Full write-up: `report/report.pdf` (source `report/report.md`). Proposal: `report/proposal.md`.

## Results (official 20k test set)

| Method | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| Random guess | 0.5003 | 0.4998 | 0.4955 |
| CIFAKE CNN (seed 42; mean over 3 seeds 0.9405 ± 0.0026) | 0.9391 | 0.9397 | 0.9865 |
| ResNet-18, trained from scratch (1 seed) | 0.9443 | 0.9445 | 0.9878 |

ResNet-18 vs CNN is within seed noise, so no clear winner. ResNet-18 here is **not** ImageNet-pretrained (see below).
Other experiments (learning rate, training-set size, input size) are in the report and `results/metrics/experiments_summary.csv`.

## Reproduce

```
pip install -r requirements.txt
python -m src.data --check          # downloads CIFAKE via kagglehub into data/ (needs Kaggle access)
python -m src.fastdata              # one-time: pack images into data/cache_*.npz (fast loading)
bash run_experiments.sh             # E1-E4 (about 80 min on 2 CPU cores); logs in results/
python -m src.evaluate --runs e1_cnn_seed42 e1_resnet_seed42 --labels "CNN (paper)" "ResNet-18 (scratch)" --figures
python -m src.gradcam --run e1_cnn_seed42 --label "CNN (paper)"
python -m src.gradcam --run e1_resnet_seed42 --label "ResNet-18"
python -m src.plots                 # E2-E4 figures + results/metrics/experiments_summary.csv
python app/demo.py --run e1_cnn_seed42   # optional Gradio demo (pip install gradio)
```

Run the other experiments' test evaluation with `python -m src.evaluate --runs <run names> --summary results/metrics/_tmp.csv`
(this writes `results/metrics/<run>_test.json`, which `src.plots` reads for E3).

## Transfer learning (not run)

ImageNet weights could not be downloaded where the experiments ran. On a machine with internet:
`python -m src.train --model resnet --pretrained --lr 1e-4 --epochs 5 --run_name resnet_pretrained` (note: `evaluate.py` rebuilds
the model without weights and loads your checkpoint, so it works unchanged).

## Layout

`src/data.py` (download + ImageFolder loaders), `src/fastdata.py` (cached in-memory loader used for training),
`src/models.py`, `src/train.py`, `src/evaluate.py`, `src/gradcam.py`, `src/plots.py`, `app/demo.py`,
`run_experiments.sh`, `results/{metrics,figures}`, `report/`.
Checkpoints (`checkpoints/`) and `data/` are git-ignored.
