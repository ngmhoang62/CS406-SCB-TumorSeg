"""Channel squeeze-and-excitation for 3D feature maps."""

import torch
from torch import nn


class ChannelSE3D(nn.Module):
    """Pool spatial dimensions per sample, then gate each feature channel."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if isinstance(reduction, bool) or not isinstance(reduction, int) or reduction <= 0:
            raise ValueError("reduction must be a positive integer")
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.excitation = nn.Sequential(
            nn.Flatten(1), nn.Linear(channels, hidden), nn.ReLU(),
            nn.Linear(hidden, channels), nn.Sigmoid(),
        )
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != self.channels:
            raise ValueError(f"Expected (B,{self.channels},D,H,W), got {tuple(x.shape)}")
        scale = self.excitation(self.pool(x))
        return x * scale[:, :, None, None, None]
