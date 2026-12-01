import torch
import torch.nn as nn

from .encoders import ResNet34Branch
from .fusion import AdaptiveLayer3Fusion
from .decoder import MultimodalFPNDecoder


class DualFPNFloodNet(nn.Module):
    """
    Dual-Encoder ResNet-34 + Adaptive Layer-3 Gated Fusion + Multimodal FPN Decoder
    for Sentinel-1 (SAR) + Sentinel-2 (Optical) flood segmentation.
    """

    def __init__(self, s1_channels: int = 2, s2_channels: int = 13, fpn_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.encoder_s1 = ResNet34Branch(s1_channels, pretrained=pretrained)
        self.encoder_s2 = ResNet34Branch(s2_channels, pretrained=pretrained)
        self.fusion = AdaptiveLayer3Fusion(channels=256)
        self.decoder = MultimodalFPNDecoder(fpn_dim=fpn_dim, mult=2)

    def forward(self, s1: torch.Tensor, s2: torch.Tensor):
        c1_s1, c2_s1, c3_s1 = self.encoder_s1(s1)
        c1_s2, c2_s2, c3_s2 = self.encoder_s2(s2)
        fused, attn_weights = self.fusion(c3_s1, c3_s2)

        c1_cat = torch.cat([c1_s1, c1_s2], dim=1)
        c2_cat = torch.cat([c2_s1, c2_s2], dim=1)
        outputs = self.decoder(c1_cat, c2_cat, fused)
        outputs["attn_weights"] = attn_weights
        return outputs
