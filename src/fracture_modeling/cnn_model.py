"""Scratch CNN architecture for binary bone-fracture X-ray classification."""

import torch.nn as nn


class FractureCNN(nn.Module):
    """
    4-block convolutional network for 1-channel 224×224 grayscale X-ray images.

    Architecture
    ------------
    Block 1: Conv(1→32)  → BN → ReLU → MaxPool  → 112×112
    Block 2: Conv(32→64) → BN → ReLU → MaxPool  →  56×56
    Block 3: Conv(64→128)→ BN → ReLU → MaxPool  →  28×28
    Block 4: Conv(128→256)→ BN → ReLU → MaxPool  →  14×14
    AdaptiveAvgPool → 4×4
    FC(256*4*4, 256) → ReLU → Dropout(0.5) → FC(256, num_classes)
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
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
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x
