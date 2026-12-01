import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLayer3Fusion(nn.Module):
    """Spatial softmax-gated fusion between SAR (f1) and Optical (f2) Layer-3 features."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.gating = nn.Sequential(
            nn.Conv2d(channels * 2, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, kernel_size=1),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor):
        weights = F.softmax(self.gating(torch.cat([f1, f2], dim=1)), dim=1)
        fused = weights[:, 0:1] * f1 + weights[:, 1:2] * f2
        return fused, weights
