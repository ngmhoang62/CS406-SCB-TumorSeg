"""Low-resolution full-volume context and voxel-center aligned sampling."""

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels):
    return next(n for n in (8, 4, 2, 1) if channels % n == 0 and channels // n >= 2)


class GlobalContext3D(nn.Module):
    """Encode a single unpadded scan; descriptor summarizes its valid extent."""

    def __init__(self, local_channels, features=(16, 32, 64), max_input_dim=128):
        super().__init__()
        if len(features) != 3 or min(features) < 2 or local_channels <= 0 or max_input_dim < 4:
            raise ValueError("Invalid global context dimensions")
        self.max_input_dim = int(max_input_dim)
        blocks = []
        previous = 2
        for channels, stride in zip(features, (1, 2, 2)):
            blocks.extend((nn.Conv3d(previous, channels, 3, stride=stride, padding=1),
                           nn.GroupNorm(_groups(channels), channels), nn.SiLU()))
            previous = channels
        self.encoder = nn.Sequential(*blocks)
        self.descriptor_projection = nn.Conv3d(features[-1] * 2, features[-1], 1)
        self.fusion_projection = nn.Conv3d(local_channels + features[-1], local_channels, 1)

    def encode(self, image, geometry=None):
        if image.ndim != 5 or image.shape[:2] != (1, 2) or min(image.shape[2:]) < 1:
            raise ValueError("Expected a single full volume with two channels")
        if geometry is None:
            from src.datasets.context import resize_global
            small, geometry = resize_global(image[0], self.max_input_dim)
            image = small.unsqueeze(0)
        shape, low_shape = geometry["full_shape"], geometry["low_shape"]
        if tuple(image.shape[2:]) != tuple(low_shape):
            raise ValueError("Low-resolution input and geometry disagree")
        low = image
        # Pad tiny axes at the high end; exclude padded cells from the descriptor.
        pad = geometry.get("pad_high", tuple(max(0, 4 - n) for n in low_shape))
        low = F.pad(low, (0, pad[2], 0, pad[1], 0, pad[0]))
        feature = self.encoder(low)
        valid_lengths = tuple((n + 3) // 4 for n in low_shape)
        valid = feature[:, :, :valid_lengths[0], :valid_lengths[1], :valid_lengths[2]]
        descriptor = valid.mean(dim=(2, 3, 4), keepdim=True).expand_as(feature)
        return self.descriptor_projection(torch.cat((feature, descriptor), dim=1)), {
            **geometry, "valid_feature_shape": valid_lengths, "feature_stride": 4}

    def sample(self, feature, geometry, patch_to_full, output_shape, local_stride=4):
        if patch_to_full.ndim != 3 or patch_to_full.shape[1:] != (4, 4):
            raise ValueError("patch_to_full must have shape (N,4,4)")
        device, dtype = feature.device, feature.dtype
        axes = [torch.arange(n, device=device, dtype=torch.float32) * local_stride for n in output_shape]
        z, y, x = torch.meshgrid(*axes, indexing="ij")
        points = torch.stack((z, y, x, torch.ones_like(z)), dim=-1)
        matrix = patch_to_full.to(device=device, dtype=torch.float32)
        # Keep voxel centers in float32 even when the backbone uses bf16.
        with torch.autocast(device_type=device.type, enabled=False):
            full = torch.einsum("nij,dhwj->ndhwi", matrix, points)[..., :3]
        full_shape = torch.tensor(geometry["full_shape"], device=device)
        low_shape = torch.tensor(geometry["low_shape"], device=device)
        valid = ((full >= -0.5) & (full < full_shape - 0.5)).all(dim=-1)
        feature_index = ((full + 0.5) * low_shape / full_shape - 0.5) / geometry.get("feature_stride", 4)
        feature_shape = torch.tensor(feature.shape[2:], device=device)
        normalized = 2 * (feature_index + 0.5) / feature_shape - 1
        grid = normalized[..., [2, 1, 0]]
        sampled = F.grid_sample(feature.float().expand(len(matrix), -1, -1, -1, -1), grid.float(),
                                mode="bilinear", padding_mode="zeros", align_corners=False)
        return (sampled * valid[:, None]).to(dtype)

    def fuse(self, local, sampled):
        return self.fusion_projection(torch.cat((local, sampled), dim=1))
