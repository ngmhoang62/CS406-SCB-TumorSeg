"""Numerical and gradient checks for 3D channel excitation."""

import pytest
import torch

from src.models.cse3d import ChannelSE3D
from src.models.factory import build_model


def test_pool_is_per_sample_and_matches_channel_equation():
    module = ChannelSE3D(4, reduction=16)
    x = torch.randn(2, 4, 3, 4, 5, requires_grad=True)
    actual = module(x)
    expected = torch.cat([module(x[i:i + 1]) for i in range(2)])
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


@pytest.mark.parametrize("channels,reduction", [(0, 16), (4, 0), (4, 1.5), (True, 1)])
def test_invalid_dimensions(channels, reduction):
    with pytest.raises(ValueError):
        ChannelSE3D(channels, reduction)


def test_cse_variant_uses_decoder_and_receives_gradient():
    model = build_model("M1", ip_mode="IP3", variant="cse",
                        config={"nnunet_features": [4, 8, 12, 16]})
    x = torch.randn(2, 2, 32, 32, 32)
    result = model(x)
    assert result.shape == (2, 1, 32, 32, 32)
    result.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.cse.parameters())
    model.eval()
    with torch.no_grad():
        assert model(x).shape == result.shape
