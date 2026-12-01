import torch
import torch.nn as nn
import torchvision.models as models


class ResNet34Branch(nn.Module):
    """Modality-specific ResNet-34 encoder returning multi-scale features (c1, c2, c3)."""

    def __init__(self, in_channels: int, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        base = models.resnet34(weights=weights)

        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            if in_channels == 3:
                self.conv1.weight.data.copy_(base.conv1.weight.data)
            else:
                # Replicate and rescale RGB weights to preserve activation variance for SAR/MSI bands
                with torch.no_grad():
                    self.conv1.weight.data = (
                        base.conv1.weight.data.repeat(1, (in_channels + 2) // 3, 1, 1)[:, :in_channels]
                        * (3.0 / in_channels)
                    )

        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = base.maxpool
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3

    def forward(self, x: torch.Tensor):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c1 = self.layer1(x)   # (B, 64, H/4, W/4)
        c2 = self.layer2(c1)  # (B, 128, H/8, W/8)
        c3 = self.layer3(c2)  # (B, 256, H/16, W/16)
        return c1, c2, c3
