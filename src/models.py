import torch.nn as nn
from torchvision import models


class SmallCNN(nn.Module):
    """CNN following the CIFAKE paper (Bird & Lotfi, Fig. 5): 2 x (Conv + ReLU + MaxPool)
    with 32 filters each, Flatten, Dense(64) + ReLU, Dense(1). The paper does not report
    kernel sizes, so 3x3 convs and 2x2 pooling are assumed. No dropout (not in the paper)."""

    def __init__(self, img_size=32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        )
        side = (((img_size - 2) // 2) - 2) // 2
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(32 * side * side, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(pretrained=False):
    """ResNet-18 with a 1-logit head. pretrained=True needs ImageNet weights
    (downloaded by torchvision; requires internet access to download.pytorch.org)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(512, 1)
    return m


def build_model(name, img_size=32, pretrained=False):
    if name == "cnn":
        return SmallCNN(img_size)
    if name == "resnet":
        return build_resnet18(pretrained)
    raise ValueError(name)
