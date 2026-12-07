"""
CASIA Dual-Stream CNN (RGB + ELA) -- exact reconstruction.

Source of truth: doctamper-ai-casia-classification.ipynb, cell 30
(`CNNFeatureExtractor`, `DualStreamCNN`). Layer order, channel widths,
kernel sizes, BatchNorm placement and classifier indices are reproduced
verbatim so that `casia_dual_stream_best.pth` loads with strict=True.

State-dict layout (67 tensors):
  rgb_branch.features.{0,1,4,5,8,9,12,13}.*   conv/bn pairs
  ela_branch.features.{...}                   identical layout
  classifier.{0,1,4,7}.*                      Linear/BN1d/Linear/Linear
"""
import torch
import torch.nn as nn


class CNNFeatureExtractor(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return torch.flatten(x, 1)


class DualStreamCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.rgb_branch = CNNFeatureExtractor(in_channels=3)
        self.ela_branch = CNNFeatureExtractor(in_channels=3)
        # Feature fusion: 256 + 256 = 512
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, rgb: torch.Tensor, ela: torch.Tensor) -> torch.Tensor:
        rgb_features = self.rgb_branch(rgb)
        ela_features = self.ela_branch(ela)
        fused = torch.cat((rgb_features, ela_features), dim=1)
        return self.classifier(fused)


def build_casia_model(architecture: str = "DualStreamCNN", num_classes: int = 2) -> nn.Module:
    if architecture != "DualStreamCNN":
        raise ValueError(f"Unknown CASIA architecture: {architecture}")
    return DualStreamCNN(num_classes=num_classes)
