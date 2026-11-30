"""Identity-initialized timing conditioning modules for 3D features."""

import torch
from torch import nn


def _check(x, metadata):
    if x.ndim != 5 or metadata is None or metadata.shape != (x.shape[0], 2):
        raise ValueError("Expected image (B,C,D,H,W) and metadata (B,2)")
    if not torch.isfinite(metadata).all():
        raise ValueError("Metadata must be finite")
    return metadata.to(device=x.device, dtype=x.dtype)


class MetadataConcat3D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        if channels < 1:
            raise ValueError("channels must be positive")
        self.projection = nn.Conv3d(channels + 2, channels, 1)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.bias.zero_()
            self.projection.weight[:, :channels, 0, 0, 0].copy_(torch.eye(channels))

    def forward(self, x, metadata):
        metadata = _check(x, metadata)
        broadcast = metadata[:, :, None, None, None].expand(-1, -1, *x.shape[2:])
        return self.projection(torch.cat([x, broadcast], dim=1))


class MetadataFiLM3D(nn.Module):
    def __init__(self, channels, hidden_dim=64):
        super().__init__()
        if channels < 1 or hidden_dim < 1:
            raise ValueError("dimensions must be positive")
        self.mlp = nn.Sequential(nn.Linear(2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 2 * channels))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, metadata):
        metadata = _check(x, metadata)
        gamma, beta = self.mlp(metadata).chunk(2, dim=1)
        return (1 + gamma[:, :, None, None, None]) * x + beta[:, :, None, None, None]
