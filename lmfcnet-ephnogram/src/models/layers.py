"""Reusable lightweight building-block layers for LMFCNet."""

from __future__ import annotations

import torch
from torch import nn


class MultiScaleDepthwiseConv1d(nn.Module):
    """Parallel depthwise-separable convolutions at several kernel sizes, fused by 1x1 conv.

    Captures short (fine QRS/S1-S2 detail), medium, and long (rhythm-level)
    temporal patterns in the same layer — this is the main addition that
    increases LMFCNet's representational capacity relative to a single
    fixed-kernel stem, while remaining lightweight (each branch is itself
    depthwise-separable).

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count (split evenly across kernel branches).
        kernel_sizes: List of kernel sizes to run in parallel, e.g. [3, 7, 15].
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_sizes: list[int]) -> None:
        super().__init__()
        n_branches = len(kernel_sizes)
        branch_channels = max(1, out_channels // n_branches)
        self.branches = nn.ModuleList([
            DepthwiseSeparableConv1d(in_channels, branch_channels, kernel_size=k)
            for k in kernel_sizes
        ])
        fused_in = branch_channels * n_branches
        self.fuse = nn.Conv1d(fused_in, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = [branch(x) for branch in self.branches]
        fused = torch.cat(outs, dim=1)
        fused = self.fuse(fused)
        fused = self.bn(fused)
        return self.act(fused)


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise separable 1D convolution: depthwise conv + pointwise conv.

    Dramatically reduces parameter count vs. a standard Conv1d while
    preserving representational capacity, which is essential to keep
    LMFCNet under the 100K-parameter budget.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size, stride=stride, padding=padding,
            groups=in_channels, bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class ResidualBlock1d(nn.Module):
    """Depthwise-separable residual block with an identity/projection shortcut."""

    def __init__(self, channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        self.conv1 = DepthwiseSeparableConv1d(channels, channels, kernel_size)
        self.conv2 = DepthwiseSeparableConv1d(channels, channels, kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        return out + identity


class SEBlock1d(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D feature maps (lightweight)."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.act = nn.ReLU(inplace=True)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        s = self.pool(x).view(b, c)
        s = self.act(self.fc1(s))
        s = self.gate(self.fc2(s)).view(b, c, 1)
        return x * s
