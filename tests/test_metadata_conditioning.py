import math

import pytest
import torch

from src.datasets.timing import fit_timing_stats, normalize_timing, parse_timing
from src.engine.inference import predict_logits
from src.models.factory import build_model


@pytest.mark.parametrize("value", [None, float("nan"), "bad", "[]", "[0]", "[False, 2]",
                                   "[3, 2]", "[-2, 0]", [1, math.inf]])
def test_invalid_times_are_missing(value):
    assert parse_timing(value)[0] is None


def test_train_only_statistics_and_missing():
    assert parse_timing("[10, 190, 200]") == (180, "observed")
    rows = [dict(patient_id=i, split=s, pre_post1_seconds=v, timing_missing=v is None)
            for i,s,v in (("a","train",90), ("b","train",110), ("c","train",None),
                          ("d","val",200), ("e","test",300))]
    first = fit_timing_stats(rows, "test")
    rows[-1]["pre_post1_seconds"] = 100000
    rows[-2]["pre_post1_seconds"] = 0
    assert first == fit_timing_stats(rows, "test")
    assert normalize_timing(110, first) == [1.,0.]
    assert normalize_timing(None, first) == [0.,1.]


@pytest.mark.parametrize("variant", ["meta-concat", "meta-film"])
def test_stage_propagation_identity_and_gradient(variant):
    model = build_model("M1", ip_mode="IP3", variant=variant, config={"nnunet_features":[4,8,12,16]})
    x = torch.randn(2,2,16,16,16)
    timing = torch.tensor([[1.5,0.],[0.,1.]])
    plain = model.network.encoder(x)
    for before, after in zip(plain, model.encode_stages(x, timing)):
        torch.testing.assert_close(before, after)
    torch.testing.assert_close(model(x, metadata=timing), model.network(x))
    optimizer = torch.optim.SGD(model.conditioner.parameters(), lr=.1)
    for _ in range(2):
        optimizer.zero_grad()
        model(x, metadata=timing).square().mean().backward()
        optimizer.step()
    for p in model.conditioner.parameters():
        assert p.grad is not None and p.grad.isfinite().all()
    conditioned = model.encode_stages(x, timing)
    assert not torch.allclose(conditioned[3], plain[3])
    torch.testing.assert_close(conditioned[3], model.network.encoder.stages[3](conditioned[2]))
    assert not torch.allclose(model(x, metadata=timing), model(x, metadata=timing.flip(0)))


def test_one_case_vector_for_every_window():
    class Predictor(torch.nn.Module):
        conditioner = True
        def forward(self, x, metadata=None):
            assert metadata.shape == (len(x), 2)
            return x[:, :1]*0 + metadata[:, :1, None, None, None]
    model = Predictor()
    x = torch.randn(1,2,17,19,21)
    for value in (2., -3.):
        result = predict_logits(model, x, "cpu", (12,12,12), 3, metadata=torch.tensor([[value,0.]]))
        torch.testing.assert_close(result, torch.full_like(result, value))
