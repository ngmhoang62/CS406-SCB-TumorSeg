"""Physical location, case membership, cache lifetime and gradient tests."""

import numpy as np
import torch
from monai.transforms import Flip, Rotate90

from src.datasets.context import CasePatches, collate_cases
from src.engine.inference import predict_logits
from src.engine.trainer import forward_patches
from src.models.factory import build_model
from src.models.global_context3d import GlobalContext3D


def ramp(shape):
    z, y, x = torch.meshgrid(*(torch.arange(n) for n in shape), indexing="ij")
    return (100*z + 10*y + x).float()


def test_crop_pad_flip_rotate_landmarks_and_case_membership():
    transform = CasePatches(["image", "mask"], (12, 16, 20), 0.5, 3, 32)
    transform.set_random_state(123)
    cases = []
    for i, shape in enumerate(((9, 19, 27), (13, 7, 21))):
        original = ramp(shape) + 1 + 10000*i
        volume = Rotate90(k=1, spatial_axes=(0, 1))(Flip(spatial_axis=2)(original[None])).as_tensor()
        image = volume.repeat(2, 1, 1, 1)
        item = {"image": image, "mask": (image[:1] > 0).float(), "patient_id": str(i)}
        cases.append(transform(item))
    batch = collate_cases(cases)
    assert len(batch["global_images"]) == 2 and len(batch["image"]) == 6
    for i, patch in enumerate(batch["image"]):
        case = batch["case_index"][i]
        full = batch["global_images"][case]
        axes = torch.meshgrid(*(torch.arange(n) for n in patch.shape[1:]), indexing="ij")
        coords = torch.stack(axes) + batch["patch_to_full"][i, :3, 3, None, None, None].long()
        valid = ((coords >= 0) & (coords < torch.tensor(full.shape[1:])[:, None, None, None])).all(0)
        torch.testing.assert_close(patch[0][valid], full[0][tuple(coords[:, valid])])
        assert (patch[0][~valid] == 0).all()


class RampPredictor(torch.nn.Module):
    """Predict the full-space ramp purely from context and SW coordinates."""

    def __init__(self):
        super().__init__()
        self.context = GlobalContext3D(4, (4, 8, 12), max_input_dim=32)
        self.calls = 0

    def forward(self, patches, *, context_features, patch_geometry, case_index):
        feature, geometry = context_features[0]
        return self.context.sample(feature, geometry, patch_geometry, patches.shape[2:], local_stride=1)


def test_window_coordinates_reconstruct_full_ramp_even_with_symmetric_padding(monkeypatch):
    model = RampPredictor().eval()
    def encode(image, geometry):
        model.calls += 1
        return image[:, :1, ::4, ::4, ::4], geometry
    monkeypatch.setattr(model.context, "encode", encode)
    scan = ramp((9, 13, 17))[None, None].repeat(1, 2, 1, 1, 1)
    for batch_size in (1, 3):
        output = predict_logits(model, scan, "cpu", (12, 8, 8), batch_size)
        torch.testing.assert_close(output, scan[:, :1], atol=0.002, rtol=1e-5)
    assert model.calls == 2


def test_downsampled_feature_centers_and_out_of_fov():
    context = GlobalContext3D(4, (4, 8, 12))
    geometry = {"full_shape": (31, 43, 55), "low_shape": (13, 19, 23)}
    feature = ramp((4, 5, 6))[None, None]
    matrix = torch.eye(4).repeat(2, 1, 1)
    matrix[0, :3, 3] = torch.tensor([7., 12., 16.])
    matrix[1, :3, 3] = -20
    out = context.sample(feature, geometry, matrix, (2, 2, 2), local_stride=4)
    for z, y, x in np.ndindex(2, 2, 2):
        full = torch.tensor([7+4*z, 12+4*y, 16+4*x])
        coord = ((full+0.5)*torch.tensor(geometry["low_shape"])/torch.tensor(geometry["full_shape"])-0.5)/4
        torch.testing.assert_close(out[0, 0, z, y, x], coord @ torch.tensor([100., 10., 1.]))
    assert not out[1].any()


def test_once_per_case_gradient_and_thin_volume(monkeypatch):
    cfg = {"nnunet_features": [4, 8, 12, 16], "improvements": {"global_context": {
           "max_input_dim": 12, "features": [4, 8, 12], "decoder_stage": 1}}}
    model = build_model("M1", ip_mode="IP3", variant="global-context", config=cfg)
    seen = []
    original = model.context.encode
    def encode(x, geometry):
        seen.append(tuple(x.shape))
        return original(x, geometry)
    monkeypatch.setattr(model.context, "encode", encode)
    t = CasePatches(["image", "mask"], (16, 16, 16), .5, 2, 12)
    t.set_random_state(42)
    batch = collate_cases([t({"image": torch.randn(2,*shape), "mask": torch.ones(1,*shape)})
                          for shape in ((1, 11, 19), (20, 23, 17))])
    out = forward_patches(model, batch["image"], batch)
    out.square().mean().backward()
    assert len(seen) == 2
    for module in (model.context.encoder, model.context.descriptor_projection, model.context.fusion_projection):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and g.isfinite().all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0


def test_case_before_crop_float16_cache_and_ram_budget(tmp_path, monkeypatch):
    import pandas as pd
    import psutil
    from scripts.run_pipeline import _resolve_cache_rate
    from src.datasets import MAMA_MIA_Dataset
    from src.preprocessing import CONTRACT_VERSION, save_case

    npz_dir = tmp_path / "npz"
    npz_dir.mkdir()
    shape = (20, 22, 24)
    image = np.random.default_rng(11).normal(size=(2, *shape)).astype(np.float32)
    mask = np.zeros((1, *shape), dtype=np.uint8)
    mask[:, 5:12, 6:13, 7:14] = 1
    save_case(npz_dir / "CASE_GC.npz", {
        "contract_version": CONTRACT_VERSION, "image": image, "mask": mask,
        "spacing": np.ones(3), "origin": np.zeros(3), "direction": np.eye(3).ravel(),
    })
    csv = tmp_path / "splits.csv"
    pd.DataFrame([{"patient_id": "CASE_GC", "split": "train", "dataset": "DUKE"}]).to_csv(csv, index=False)

    ds = MAMA_MIA_Dataset(
        csv, npz_dir, split="train", ip_mode="IP3", patch_size=(16, 16, 16),
        cache_rate=1.0, seed=42, patches_per_case=2, cache_dtype="float16",
        spatial_transform_mode="case_before_crop", context_max_dim=12,
    )
    sample = ds[0]
    assert len(sample["patches"]) == 2
    assert sample["patches"][0]["image"].dtype == torch.float32
    assert sample["patches"][0]["mask"].dtype == torch.float32
    assert sample["global_image"].dtype == torch.float32
    assert max(sample["global_image"].shape[1:]) <= 12

    fake_mem = type("Mem", (), {"total": 53 * 1024 ** 3, "available": 49 * 1024 ** 3})()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: fake_mem)
    assert _resolve_cache_rate(1.0, "IP3", "float16", False, case_first=True) <= 0.45
