"""Checkpoint compatibility, isolated run settings and downstream reporting contracts."""

from argparse import Namespace
import json

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.run_pipeline import evaluate, infer, run_directory, train
from src.engine.trainer import Trainer
from src.evaluation.reporting import case_diagnostics, grouped_metrics, permute_observed
from src.models.factory import build_model
from src.models.improvements import canonical_run, resolve_improvement_spec
from test_improvements import improvement_data


def test_encoder_decoder_parity_and_legacy_boundary_defaults():
    model = build_model("M1", config={"nnunet_features": [4, 8, 12, 16]}).eval()
    image = torch.randn(2, 2, 16, 16, 24)
    with torch.no_grad():
        skips = model.encode_stages(image)
        for actual, reference in zip(skips, model.network.encoder(image)):
            torch.testing.assert_close(actual, reference)
        torch.testing.assert_close(model.decode_stages(skips), model.network(image))
    run = {"variant": "boundary", "contract": "test", "config": {"training": {}},
           "boundary_weight": .3, "boundary_radius": 2}
    current = {**run, "config": {"training": {"spatial_transform_mode": "patch_after_crop"}},
               "improvement_spec": {"variant": "boundary", "weight": .3, "radius": 2}, "spec_version": 1}
    assert canonical_run(run) == canonical_run(current)


@pytest.mark.parametrize("variant,group,options", [
    ("global-context", "global_context", {"align_corners": True}),
    ("global-context", "global_context", {"max_input_dim": 0}),
    ("cse", "cse", {"decoder_stage": 99}), ("cse", "cse", {"reduction": False}),
    ("meta-film", "metadata", {"feature_set": "subtype"}),
    ("boundary", "boundary", {"weight": float("inf")})])
def test_bad_spec_rejected(variant, group, options):
    with pytest.raises(ValueError):
        resolve_improvement_spec(variant, {"improvements": {group: options}})


@pytest.mark.parametrize("variant", ["baseline", "dual-add", "dual-gated", "boundary", "cse",
                                      "global-context", "meta-concat", "meta-film"])
def test_interrupted_epoch_resume_and_maskless_export(improvement_data, variant, monkeypatch):
    root, csv, cfg = improvement_data
    cfg["training"].update(epochs=2)
    cfg["model"] = {"nnunet_features": [4,8,12,16]}
    cfg["improvements"] = {"global_context": {"max_input_dim": 12, "features":[4,8,12]}}
    cfg["paths"]["conditioning_metadata_csv"] = str(root / "sidecar.csv")
    df = pd.read_csv(csv)
    df.assign(pre_post1_seconds=[95., None, 90.], timing_missing=[0,1,0])[
        ["patient_id","pre_post1_seconds","timing_missing"]].to_csv(root / "sidecar.csv", index=False)
    args = Namespace(model="M1", ip="IP3", device="cpu", variant=variant, split="val",
                     case=root / "unlabelled.npz", output=root / "pred", metadata_json=None)
    original = Trainer._epoch
    n = 0
    def interrupted(self, loader, training):
        nonlocal n
        if training:
            n += 1
            if n == 2:
                raise InterruptedError("end of session")
        return original(self, loader, training)
    with monkeypatch.context() as m:
        m.setattr(Trainer, "_epoch", interrupted)
        with pytest.raises(InterruptedError):
            train(args, cfg)
    directory = run_directory(cfg,"M1","IP3",variant)
    assert torch.load(directory / "last.pt", weights_only=True)["epoch"] == 1
    with monkeypatch.context() as m:
        def unexpected_fit(*args):
            raise AssertionError("Resume refit timing")
        m.setattr("src.datasets.metadata.fit_timing_stats", unexpected_fit)
        train(args, cfg)
        evaluate(args, cfg)
    assert list(pd.read_csv(directory / "history.csv").epoch) == [1, 2]
    with np.load(root / "case_test.npz") as case:
        np.savez(args.case, **{key:case[key] for key in case.files if key != "mask"})
    infer(args, cfg)
    assert (args.output / "mask.nii.gz").is_file()
    if variant.startswith("meta-"):
        record = json.loads((args.output / "inference_record.json").read_text())
        assert record["timing_missing"] is True
        with (root / "sidecar.csv").open("a") as f:
            f.write("\n")
        with pytest.raises(ValueError, match="sidecar changed"):
            evaluate(args, cfg)
        stats = json.loads((directory / "metadata_stats.json").read_text())
        stats["feature_order"].reverse()
        (directory / "metadata_stats.json").write_text(json.dumps(stats))
        with pytest.raises(ValueError, match="statistics differ"):
            train(args, cfg)


def test_component_metrics_connectivity_and_infinite_hd95():
    gt = np.zeros((6,6,6), bool)
    gt[0,0,0] = gt[1,1,1] = gt[5,5,5] = True
    pred = np.zeros_like(gt)
    pred[1,1,1] = pred[0,5,0] = True
    row = case_diagnostics(pred, gt, [2,1,1], quartile=6)
    assert (row["gt_components"], row["detected_components"], row["fp_components"]) == (2,1,1)
    assert row["size_group"] == "small" and row["gt_volume_mm3"] == 6
    frame = pd.DataFrame([{**row,"dataset":"a","dice":0.5,"hd95_mm":float("inf")}])
    grouped = grouped_metrics(frame, "dataset").iloc[0]
    assert grouped.hd95_inf_cases == 1 and np.isinf(grouped.hd95_mm)


def test_timing_permutation_stays_within_cohort_and_preserves_missing():
    frame = pd.DataFrame({"patient_id":list("abcd"),"dataset":["x","x","x","y"]})
    vec = {"a":[-1.,0.],"b":[1.,0.],"c":[0.,1.],"d":[3.,0.]}
    for seed in range(20):
        result = permute_observed(frame,vec,seed)
        assert sorted([result["a"], result["b"]]) == sorted([vec["a"],vec["b"]])
        assert result["c"] == vec["c"] and result["d"] == vec["d"]
