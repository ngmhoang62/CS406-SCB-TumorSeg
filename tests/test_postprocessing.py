import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from src.postprocessing import postprocess
from scripts.run_postprocessing import apply, tune


def test_hysteresis_and_largest_probability_mass():
    prob = np.zeros((12, 12, 12), np.float32)
    prob[2, 2, 2] = 0.9
    prob[2, 2, 3:5] = 0.45
    prob[9, 9, 9] = 0.45
    mask = postprocess(prob, {"level": "PP1", "low": .4, "high": .8})
    assert mask[2, 2, 4] and not mask[9, 9, 9]
    prob[6:9, 6:9, 6:9] = .51
    prob[1:4, 1:4, 1:4] = .95
    mask = postprocess(prob, {"level": "PP2"})
    assert mask[2, 2, 2] and not mask[7, 7, 7]


def test_multifocal_fallback_distance_laterality_and_holes():
    prob = np.zeros((15, 20, 40), np.float32)
    prob[3:8, 3:8, 4:9] = .9
    prob[5, 5, 6] = 0
    prob[3:5, 3:5, 12:14] = .85
    prob[3:5, 3:5, 26:28] = .9
    cfg = {"level": "PP3", "v_min": 1000, "v_sec": 4, "alpha": .01, "peak": .8, "r_max": 7}
    mask = postprocess(prob, cfg, bilateral=True)
    assert mask[5, 5, 6] and mask[3, 3, 12] and not mask[3, 3, 26]
    cfg["r_max"] = 2
    assert not postprocess(prob, cfg, bilateral=True)[3, 3, 12]
    assert not postprocess(np.zeros_like(prob), cfg).any()


def test_probability_input_validation():
    with pytest.raises(ValueError):
        postprocess(np.full((3,3,3), np.nan), {"level": "PP0"})


def test_tune_and_apply_locked_on_synthetic_validation(tmp_path):
    data = tmp_path / "cases"
    data.mkdir()
    metadata = tmp_path / "splits.csv"
    excel = tmp_path / "clinical.xlsx"
    outputs = tmp_path / "outputs"
    rows = [{"patient_id": "case_a", "dataset": "DUKE", "split": "val"}]
    pd.DataFrame(rows).to_csv(metadata, index=False)
    pd.DataFrame([{"patient_id":"case_a", "bilateral_mri":1, "multifocal_cancer":1}]).to_excel(
        excel, sheet_name="dataset_info", index=False)
    mask = np.zeros((1, 10, 10, 10), dtype=np.uint8)
    mask[:, 2:6, 2:6, 2:6] = 1
    direction = np.diag([-1., -1., 1.]).ravel()
    np.savez(data / "case_a.npz", mask=mask, spacing=np.ones(3), origin=np.zeros(3), direction=direction)
    for model in ("M1", "M2", "M3"):
        source = outputs / f"{model}_IP3" / "val"
        source.mkdir(parents=True)
        prob = sitk.GetImageFromArray(mask[0].astype(np.float32) * .9)
        prob.SetDirection(tuple(direction))
        sitk.WriteImage(prob, str(source / "case_a_prob.nii.gz"))
        lock = {"checkpoint_sha256":model,"ip":"IP3","data_signature":"data",
                "threshold":.5,"patch_size":[8,8,8],"overlap":.5,"small_threshold_mm3":64}
        (source / "evaluation_config.json").write_text(json.dumps(lock))
    cfg = {"paths":{"splits_metadata_csv":str(metadata),"clinical_excel":str(excel),
                    "processed_npz_dir":str(data),"outputs_dir":str(outputs),
                    "postprocessing_dir":str(outputs / "postprocessing")}}
    tune(cfg)
    locked = json.loads((outputs / "postprocessing" / "postprocessing_config.json").read_text())
    assert locked["selected"]["level"] == "PP0"
    apply(cfg, "M2", "val")
    result = outputs / "M2_IP3" / "val_postprocessed"
    assert (result / "case_a_mask.nii.gz").is_file()
    assert pd.read_csv(result / "metrics.csv").dice.iloc[0] == 1
    with pytest.raises(FileExistsError):
        tune(cfg)
