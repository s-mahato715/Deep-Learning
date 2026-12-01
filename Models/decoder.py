import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """3x3 Conv-BatchNorm-ReLU building block."""

    def __init__(self, in_c: int, out_c: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class MultimodalFPNDecoder(nn.Module):
    """Top-down FPN decoder with cross-scale aggregation and boundary-guided multi-task heads."""

    def __init__(self, fpn_dim: int = 128, mult: int = 2):
        super().__init__()
        self.lat3 = nn.Conv2d(256, fpn_dim, kernel_size=1)
        self.lat2 = nn.Sequential(
            nn.Conv2d(128 * mult, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.ReLU(inplace=True),
        )
        self.lat1 = nn.Sequential(
            nn.Conv2d(64 * mult, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.ReLU(inplace=True),
        )

        self.smooth3 = ConvBlock(fpn_dim, fpn_dim)
        self.smooth2 = ConvBlock(fpn_dim, fpn_dim)
        self.smooth1 = ConvBlock(fpn_dim, fpn_dim)

        self.p3_to_p1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(fpn_dim, fpn_dim),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(fpn_dim, fpn_dim),
        )
        self.p2_to_p1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(fpn_dim, fpn_dim),
        )
        self.fuse_conv = ConvBlock(fpn_dim * 3, fpn_dim)

        self.up_stride2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(fpn_dim, 64),
        )
        self.up_stride1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(64, 32),
        )

        self.boundary_head = nn.Conv2d(32, 1, 1)
        self.boundary_proj = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.head_all_water = nn.Conv2d(32, 1, 1)
        self.head_perm_water = nn.Conv2d(32, 1, 1)
        self.head_temp_water = nn.Conv2d(32, 1, 1)

    def forward(self, c1: torch.Tensor, c2: torch.Tensor, p3_fused: torch.Tensor):
        p3 = self.smooth3(self.lat3(p3_fused))
        l2 = self.lat2(c2)
        p2 = self.smooth2(l2 + F.interpolate(p3, size=l2.shape[2:], mode="bilinear", align_corners=False))
        l1 = self.lat1(c1)
        p1 = self.smooth1(l1 + F.interpolate(p2, size=l1.shape[2:], mode="bilinear", align_corners=False))

        f_agg = self.fuse_conv(torch.cat([p1, self.p2_to_p1(p2), self.p3_to_p1(p3)], dim=1))
        d1 = self.up_stride1(self.up_stride2(f_agg))

        b_logits = self.boundary_head(d1)
        guided = d1 + self.boundary_proj(torch.sigmoid(b_logits))

        return {
            "all_water": self.head_all_water(guided),
            "perm_water": self.head_perm_water(guided),
            "temp_water": self.head_temp_water(guided),
            "boundary": b_logits,
        }
