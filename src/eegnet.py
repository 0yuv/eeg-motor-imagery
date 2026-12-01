"""EEGNet for four-class motor imagery, written from the paper.

Reference architecture (Lawhern et al., 2018, "EEGNet: a compact convolutional
neural network for EEG-based brain-computer interfaces"):

    Block 1  temporal convolution   (1, T) depthwise over time, F1 filters
             batch norm, ELU
    Block 2  spatial convolution    (C, 1) depthwise over channels, D*F1 filters
             batch norm, ELU, average pool, dropout
    Block 3  separable convolution  (1, 16) depthwise then pointwise, F2 filters
             batch norm, ELU, average pool, dropout
    Head     flatten, dropout, dense to n_classes

It is intentionally small (about 2k parameters for F1=8, D=2, F2=16), which is
the point of the paper: a compact model trained from little data.

Written in plain PyTorch so the learning guide can step through every shape.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class EEGNet(nn.Module):
    def __init__(self, n_channels: int = 22, n_times: int = 1000,
                 n_classes: int = 4, F1: int = 8, D: int = 2,
                 F2: int = 16, kernel_len: int = 64, dropout: float = 0.25):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes

        # Block 1: temporal convolution. (B, 1, C, T) -> (B, F1, C, T)
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_len), padding=(0, kernel_len // 2),
                               bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        # Block 2: depthwise spatial convolution across channels.
        # groups=F1 means each of the F1 feature maps is filtered separately
        # across channels, then D feature maps are produced per input map.
        self.conv2 = nn.Conv2d(F1, D * F1, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(D * F1)
        self.pool2 = nn.AvgPool2d((1, 4))
        self.drop2 = nn.Dropout(dropout)

        # Block 3: separable convolution, depthwise over time then pointwise.
        self.conv3a = nn.Conv2d(D * F1, D * F1, (1, 16), padding=(0, 8),
                                groups=D * F1, bias=False)
        self.conv3b = nn.Conv2d(D * F1, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool3 = nn.AvgPool2d((1, 8))
        self.drop3 = nn.Dropout(dropout)

        self.elu = nn.ELU()

        # Compute the flattened size with a dry forward pass on a dummy input.
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            n_flat = self._features(dummy).shape[1]
        self.n_flat = n_flat
        self.fc = nn.Linear(n_flat, n_classes)

    def _features(self, x):
        x = self.bn1(self.conv1(x))
        x = self.elu(x)

        x = self.bn2(self.conv2(x))
        x = self.elu(x)
        x = self.pool2(x)
        x = self.drop2(x)

        x = self.conv3a(x)
        x = self.conv3b(x)
        x = self.bn3(x)
        x = self.elu(x)
        x = self.pool3(x)
        x = self.drop3(x)
        return x.flatten(1)

    def forward(self, x):
        # x: (B, C, T) -> (B, 1, C, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        return self.fc(self._features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def make_model(n_channels: int, n_times: int, n_classes: int = 4) -> EEGNet:
    return EEGNet(n_channels=n_channels, n_times=n_times, n_classes=n_classes)


if __name__ == "__main__":
    m = make_model(22, 1000)
    print(f"EEGNet parameters: {count_parameters(m)}")
    x = torch.randn(4, 22, 1000)
    y = m(x)
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}")
    assert y.shape == (4, 4)
    print("shape check passed")
