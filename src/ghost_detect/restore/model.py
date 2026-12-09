"""Residual + SE + ASPP 5-level U-Net for reconstructing solid text from Ghost Font outlines."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class _ResDoubleConv(nn.Module):
    """Residual double-conv block with SiLU activations and SE attention."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se = _SEBlock(out_ch)
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.se(self.conv2(h))
        return self.act(h + self.skip(x))


class _ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling bottleneck for multi-scale global context."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        branch_ch = out_ch // 4
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, branch_ch, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(branch_ch),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, branch_ch, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
        )
        self.proj = nn.Sequential(
            nn.Conv2d(branch_ch * 4, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        p = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), p], dim=1)
        return self.proj(out)


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = _ResDoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class GhostRestoreUNet(nn.Module):
    """5-level Residual-SE-ASPP U-Net mapping [narrow_blobs, lattice_phase] -> solid glyph logits."""

    def __init__(self, in_channels: int = 2, base_channels: int = 36) -> None:
        super().__init__()
        c = base_channels
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.enc1 = _ResDoubleConv(in_channels, c)
        self.enc2 = _ResDoubleConv(c, c * 2)
        self.enc3 = _ResDoubleConv(c * 2, c * 4)
        self.enc4 = _ResDoubleConv(c * 4, c * 8)
        self.enc5 = _ResDoubleConv(c * 8, c * 8)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            _ResDoubleConv(c * 8, c * 12),
            _ASPP(c * 12, c * 12),
        )

        self.up5 = _UpBlock(c * 12, c * 8, c * 8)
        self.up4 = _UpBlock(c * 8, c * 8, c * 6)
        self.up3 = _UpBlock(c * 6, c * 4, c * 4)
        self.up2 = _UpBlock(c * 4, c * 2, c * 2)
        self.up1 = _UpBlock(c * 2, c, c)

        self.head = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))

        b = self.bottleneck(self.pool(e5))

        d5 = self.up5(b, e5)
        d4 = self.up4(d5, e4)
        d3 = self.up3(d4, e3)
        d2 = self.up2(d3, e2)
        d1 = self.up1(d2, e1)
        return self.head(d1)
