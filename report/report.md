---
title: "Detecting AI-Generated Images on CIFAKE: Reproducing a CNN Detector and Comparing It with ResNet-18"
subtitle: "CSE 429, Final Project (review and implement)"
---

**Team:**  
Mohamed Essam Fouad (ID 120230125)  
Rawnaa Usama Ahmed (ID 120230090)

## Abstract

AI image generators now produce pictures that people cannot reliably tell from photographs. We study the binary problem "real photo or AI-generated?" on CIFAKE, a dataset of 60,000 real CIFAR-10 images and 60,000 Stable Diffusion v1.4 fakes at 32x32 pixels. We reimplement the small CNN of the CIFAKE paper (Bird and Lotfi), implement a ResNet-18 detector (He et al.), add random-guess and majority-class baselines, and use Grad-CAM (Selvaraju et al., used as an analysis tool) to look inside both models. On the official 20,000-image test set the CNN reaches **93.9%** accuracy (94.05% ± 0.26 over three seeds) and ResNet-18 reaches **94.4%**, against 50.0% for random guessing. The two detectors are statistically hard to separate, because the gap is about as large as the seed-to-seed variation of the CNN. Accuracy rises steadily with training data, ResNet-18 prefers a high learning rate when trained from scratch, and a larger input (64 px) helps it. Grad-CAM suggests that the CNN judges real images from diffuse evidence and flags fake images from small, sparse regions that are often at the borders, away from the object, while ResNet-18 attends differently, which we could not explain.

## 1. Introduction

Diffusion models such as Stable Diffusion can create convincing images from a text prompt. This is useful for creative work, but it also makes misinformation and fake evidence cheap to produce. A detector that takes an image and returns "real" or "AI-generated" with a confidence score is a basic building block for moderation and provenance tools.

Earlier work showed that detectors trained on one generator can find tell-tale traces that generalize surprisingly far (Wang et al., 2020). CIFAKE (Bird and Lotfi, 2023) brings the problem to a small, easy-to-run setting: the fakes imitate the ten CIFAR-10 classes, and a very small CNN already scores about 93%. Our goals are to (1) reproduce that detector, (2) check whether a standard deeper architecture does better, and (3) explain what the models rely on. We do not claim to solve generalization to unseen generators, which we leave as future work.

## 2. Approach

**Data.** CIFAKE has 100,000 training images (50,000 real, 50,000 fake) and 20,000 test images (10,000 each); every image is 32x32 RGB. We keep the official test set untouched and hold out a seeded random 10% of the training images (10,000) for validation, so models train on 90,000 images. Labels: REAL = 0, FAKE = 1. Preprocessing is ImageNet mean/std normalization with a random horizontal flip as the only augmentation. Bilinear upsampling is used where a larger input size is tested.

**Method A, CIFAKE CNN.** Following Fig. 5 of the paper: two blocks of Conv + ReLU + MaxPool with 32 filters each, then Flatten, Dense(64) + ReLU and a single output unit (84,001 parameters). The paper does not report kernel sizes, optimizer, epochs or dropout, so we assume 3x3 convolutions, 2x2 pooling, Adam (lr 1e-3), 10 epochs and no dropout.

**Method B, ResNet-18.** The torchvision ResNet-18 with a one-logit head. **It is trained from scratch**, not fine-tuned from ImageNet weights: the weights could not be downloaded in the environment where the experiments were run. The code has a `--pretrained` flag for the transfer-learning variant, but we have not run it, so no result here concerns pretraining.

**Baselines.** Uniform random guessing (seeded) and always predicting one class.

**Training.** Binary cross-entropy on the logit, Adam, batch size 128, best checkpoint by validation accuracy. All experiments run on CPU (two cores). The CNN trains in about 3.5 minutes (10 epochs); ResNet-18 takes about 15 minutes (6 epochs).

**Choosing the ResNet learning rate.** We compared 1e-3, 1e-4 and 1e-5 on validation accuracy (Experiment 2) and used the best, 1e-3, for every other ResNet run. The test set was never used for any choice.

**Code reused vs written.** Reused: PyTorch and torchvision (layers, ResNet-18, optimizer), scikit-learn (metrics), and the CIFAKE data. Written by us: the data pipeline (the first version using Antigravity, then a fast in-memory loader), both training loops, evaluation with baselines, Grad-CAM (implemented directly from the paper's equations with forward/backward hooks), the experiment driver and the demo app.

**Obstacles.** (i) Pretrained weights were unreachable, so ResNet is from scratch. (ii) Reading 120,000 small PNGs every epoch was too slow on CPU, so images are decoded once into a uint8 array cache. (iii) The `grad-cam` package would not install, which is why Grad-CAM is hand-written.

<div style="page-break-before:always"></div>

## 3. Experiments and results

All accuracies are on the 20,000-image test set unless marked "val" (the 10,000-image validation split). Every number is in `results/metrics/`.

### 3.1 Main comparison (Experiment 1)

| Method | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random guess | 0.5003 | 0.5003 | 0.4993 | 0.4998 | 0.4955 |
| Majority class | 0.5000 | 0.0000 | 0.0000 | 0.0000 | n/a |
| CIFAKE CNN (seed 42) | 0.9391 | 0.9307 | 0.9488 | 0.9397 | 0.9865 |
| ResNet-18, from scratch (seed 42) | 0.9443 | 0.9418 | 0.9471 | 0.9445 | 0.9878 |

(FAKE is the positive class.) Confusion matrices, as [[real correct, real flagged fake], [fake missed, fake correct]]: CNN [[9294, 706], [512, 9488]]; ResNet-18 [[9415, 585], [529, 9471]].

![Confusion matrix, CIFAKE CNN](figures/cm_e1_cnn_seed42.png){width=40%} ![Confusion matrix, ResNet-18](figures/cm_e1_resnet_seed42.png){width=40%}

*Figure: confusion matrices on the 20,000-image test set. Rows are the true class and columns the predicted class. The diagonal cells are correct predictions; the top-right cell counts real images flagged as fake and the bottom-left cell counts fakes that were missed.*

Over three seeds (42, 43, 44) the CNN scores 0.9391, 0.9442 and 0.9383, mean **0.9405**, standard deviation 0.0026. ResNet-18 was run with one seed only. Its 0.9443 is 0.4 points above the CNN mean, which is within the spread of the CNN across seeds, so **we cannot claim that ResNet-18 is better**; we can say it is at least as good. The CNN result is consistent with the roughly 93% reported by the CIFAKE paper (which reports validation numbers; our figures are on the test set).

Both detectors make slightly more errors on real images than on fake ones (they call a real image fake 585 to 706 times out of 10,000), and the ROC-AUC of about 0.987 shows the confidence scores rank images well.

![Training curves for the main comparison](figures/e1_curves.png){width=85%}

The CNN is still improving at epoch 10 (best epoch = last), so it is probably slightly under-trained; ResNet-18's validation accuracy is noisier and peaked at epoch 4.

<div style="page-break-before:always"></div>

### 3.2 Learning rate (Experiment 2)

ResNet-18 from scratch, 25% of the training data, 4 epochs, best validation accuracy:

| Learning rate | 1e-5 | 1e-4 | 1e-3 |
|---|---|---|---|
| Val accuracy | 0.8004 | 0.8859 | 0.9062 |

![Learning-rate study](figures/e2_lr.png){width=45%}

Accuracy rises with the learning rate. This is expected for training from scratch with only 4 short epochs: a small learning rate has not moved the weights far enough. It is also a caveat: **1e-3 is the largest value we tried, so the true optimum may be higher.** (The usual advice of 1e-4 or lower applies to fine-tuning pretrained weights, which we did not run.)

### 3.3 Training-set size (Experiment 3)

| Training data | 10% | 25% | 50% | 100% |
|---|---|---|---|---|
| CNN (test acc) | 0.8843 | 0.9210 | 0.9270 | 0.9391 |
| ResNet-18 (test acc) | 0.8942 | 0.9204 | 0.9354 | 0.9443 |

![Accuracy vs training-set size](figures/e3_size.png){width=60%}

Both models improve with more data, with the biggest gains from 10% to 25% and still no sign of saturation at 100%, which suggests more data or longer training would help. ResNet-18 is ahead at 10%, 50% and 100%, and tied at 25%. Each point is a single run, so differences of a few tenths of a point are within noise.

### 3.4 Input size (Experiment 4)

ResNet-18, 25% of the data, 4 epochs, best validation accuracy: **0.9062 at 32 px vs 0.9215 at 64 px**. Upsampling the images gives the network's strided early layers more resolution to work with, at about 3x the compute per epoch (about 130 s vs 45 s per epoch here). One run each.

<div style="page-break-before:always"></div>

## 4. Qualitative results

![CNN: correct and misclassified examples](figures/examples_e1_cnn_seed42.png){width=95%}

![ResNet-18: correct and misclassified examples](figures/examples_e1_resnet_seed42.png){width=95%}

The misclassified images shown are the first few errors in test order, so they are examples, not a representative sample. Many are real images that look unusual to the eye: heavy blur, low contrast, plain or washed-out backgrounds. Such images lack the fine texture of typical CIFAR photos and look "smooth", which is also a trait of generated images.

### Grad-CAM

![Grad-CAM for the CNN](figures/gradcam_e1_cnn_seed42.png){width=48%} ![Grad-CAM for ResNet-18](figures/gradcam_e1_resnet_seed42.png){width=48%}

*Figure: Grad-CAM heatmaps. Left: CIFAKE CNN (last convolutional layer). Right: ResNet-18 (layer2, 4x4 map). Each panel shows correctly classified real, correctly classified fake and misclassified test images.*

We computed Grad-CAM (explaining the predicted class) for 600 real and 600 fake test images. For the CNN we use its last convolutional layer. For ResNet-18 we use the output of `layer2` (a 4x4 map), because its last block gives a 1x1 map at 32x32 input, which makes the heatmap meaningless (we first produced that figure, saw it was a flat color, and replaced it). The two maps are therefore from different depths and are not directly comparable. We looked at six examples per group by eye.

**CNN.**

- Correctly recognized **real** images show broad, diffuse activation across the object and its surroundings.
- Correctly recognized **fake** images show little activation, concentrated in small regions that are often at the image borders or in the background, with the main object receiving almost none.
- Misclassified real images also show small, localized hot spots, consistent with the model being fooled by a local pattern that resembles a generation artifact.

This agrees with the CIFAKE paper's reading that the detector relies on background and edge imperfections rather than on the object itself.

**ResNet-18 (layer2).** The pattern is different. For fake images the attention covers the object and a large part of its surroundings; for real images it is concentrated on one or two background or corner patches, and several correctly recognized real images show attention in the top-left corner. The misclassified real images show attention on the object or the lower part of the frame.

So the two detectors do not appear to look at the same evidence. We have no measurement to explain the difference (it may come from architecture, from the layer chosen, or from chance), and six images per group is far too few to draw firm conclusions. A possible reason for the CNN's border-focused fake detections, which we did not test, is that the fakes were rendered at 512 px and shrunk to 32 px, leaving different traces from native CIFAR-10 images.

## 5. Conclusion and future work

A very small CNN already separates real from Stable Diffusion images at about 94% on CIFAKE, and ResNet-18 trained from scratch matches or slightly exceeds it, without a clear winner. Both are far above the 50% baseline. Performance grows with data, and the the explanations suggest the CNN relies on local artifacts rather than on the object.

**Limitations.** One generator and one tiny resolution, so these numbers say nothing about other generators or realistic image sizes. One seed for ResNet-18 and for all E2 to E4 runs. Short training budgets (4 to 10 epochs) chosen for CPU time. No pretrained variant. The learning-rate optimum may lie outside the tried range.

**Future work.** (1) ImageNet-pretrained ResNet-18 fine-tuning (flag already in the code). (2) Train on CIFAKE and test on images from another generator, following Wang et al. (3) Robustness to JPEG compression and resizing. (4) More seeds and longer training. (5) A quantitative Grad-CAM analysis, such as how much attention falls on the central object.

## References

1. J. J. Bird and A. Lotfi. *CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images.* arXiv:2303.14126, 2023 (IEEE Access, 2024).
2. K. He, X. Zhang, S. Ren and J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. arXiv:1512.03385.
3. R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. arXiv:1610.02391.
4. S.-Y. Wang, O. Wang, R. Zhang, A. Owens and A. A. Efros. *CNN-generated images are surprisingly easy to spot... for now.* CVPR 2020. arXiv:1912.11035.
5. A. Paszke et al. PyTorch; F. Pedregosa et al. scikit-learn (software).
