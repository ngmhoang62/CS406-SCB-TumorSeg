import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk

from scipy import ndimage as ndi

from src.evaluation.metrics import prepare_truth_surface_cache, segmentation_metrics
from src.postprocessing import postprocess
from scripts.run_pipeline import manifest_matches_signature, preprocessing_signature
from scripts.run_postprocessing import apply, is_ras_direction, prepare_truth_cache, score, tune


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


def test_oblique_ras_direction_and_ckdtree_hd95_equivalence():
    assert is_ras_direction([-0.999, 0.0, -0.037, 0.0, -1.0, 0.0, -0.037, 0.0, 0.999])
    assert not is_ras_direction([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    rng = np.random.default_rng(7)
    truth = np.zeros((16, 18, 20), dtype=bool)
    truth[4:10, 5:11, 6:12] = True
    pred = np.zeros_like(truth)
    pred[5:11, 4:10, 7:14] = True
    pred[1, 1, 1] = True
    spacing = (1.5, 1.0, 2.0)

    s6 = ndi.generate_binary_structure(3, 1)
    ps = pred ^ ndi.binary_erosion(pred, s6)
    ts = truth ^ ndi.binary_erosion(truth, s6)
    ref_hd95 = max(
        float(np.percentile(ndi.distance_transform_edt(~ts, sampling=spacing)[ps], 95)),
        float(np.percentile(ndi.distance_transform_edt(~ps, sampling=spacing)[ts], 95)),
    )
    m_uncached = segmentation_metrics(pred, truth, spacing)
    cache = prepare_truth_surface_cache(truth, spacing)
    m_cached = segmentation_metrics(pred, truth, spacing, truth_surface_cache=cache)
    assert abs(m_uncached["hd95_mm"] - ref_hd95) < 1e-6
    assert abs(m_cached["hd95_mm"] - ref_hd95) < 1e-6
    assert m_cached["dice"] == pytest.approx(m_uncached["dice"])

    prob = rng.uniform(0.0, 0.2, size=(14, 14, 30)).astype(np.float32)
    prob[3:8, 3:8, 3:8] = 0.95
    prob[3:5, 3:5, 11:13] = 0.88
    # Distance along x is (11 - 7) * 2.0 = 8.0 mm; r_max=8.5 keeps it, r_max=7.5 drops it.
    pp3_keep = postprocess(prob, {"level": "PP3", "v_min": 5, "v_sec": 4, "alpha": 0.01, "peak": 0.8, "r_max": 8.5},
                           spacing_zyx=spacing, bilateral=True)
    pp3_drop = postprocess(prob, {"level": "PP3", "v_min": 5, "v_sec": 4, "alpha": 0.01, "peak": 0.8, "r_max": 7.5},
                           spacing_zyx=spacing, bilateral=True)
    assert pp3_keep[3:5, 3:5, 11:13].all()
    assert not pp3_drop[3:5, 3:5, 11:13].any()


def test_tune_recall_tolerance_allows_minor_recall_dip(tmp_path):
    data = tmp_path / "cases"
    data.mkdir()
    metadata = tmp_path / "splits.csv"
    excel = tmp_path / "clinical.xlsx"
    outputs = tmp_path / "outputs"
    pd.DataFrame([{"patient_id": "case_m", "dataset": "DUKE", "split": "val"}]).to_csv(metadata, index=False)
    pd.DataFrame([{"patient_id": "case_m", "bilateral_mri": 0, "multifocal_cancer": 1}]).to_excel(
        excel, sheet_name="dataset_info", index=False)

    # 100 disjoint GT components: 99 confident foci (prob=0.95) + 1 weak focus (prob=0.55) so PP1 (t=0.6) lowers recall by 0.01.
    # Plus a 12-voxel distant FP speckle at prob=0.55 so PP1 (t=0.6) removes the FP and improves Dice, HD95, and fp_components.
    mask = np.zeros((1, 20, 20, 200), dtype=np.uint8)
    prob_arr = np.zeros((20, 20, 200), dtype=np.float32)
    mask[0, 1:4, 1:4, 1:4] = 1
    prob_arr[1:4, 1:4, 1:4] = 0.95
    for k in range(98):
        z = 6 + 2 * (k // 49)
        y = 1 + 2 * ((k % 49) // 7)
        x = 1 + 2 * (k % 7)
        mask[0, z, y, x] = 1
        prob_arr[z, y, x] = 0.95
    mask[0, 18, 18, 195] = 1
    prob_arr[18, 18, 195] = 0.55
    prob_arr[18, 18, 150:162] = 0.55

    direction = np.diag([-1.0, -1.0, 1.0]).ravel()
    np.savez(data / "case_m.npz", mask=mask, spacing=np.ones(3), origin=np.zeros(3), direction=direction)
    for model in ("M1", "M2", "M3"):
        source = outputs / f"{model}_IP3" / "val"
        source.mkdir(parents=True)
        img = sitk.GetImageFromArray(prob_arr)
        img.SetDirection(tuple(direction))
        sitk.WriteImage(img, str(source / "case_m_prob.nii.gz"))
        lock = {"checkpoint_sha256": model, "ip": "IP3", "data_signature": "data",
                "threshold": 0.5, "patch_size": [8, 8, 8], "overlap": 0.5, "small_threshold_mm3": 64}
        (source / "evaluation_config.json").write_text(json.dumps(lock))
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps([{"level": "PP0"}, {"level": "PP1", "threshold": 0.6}]))
    cfg = {"paths": {"splits_metadata_csv": str(metadata), "clinical_excel": str(excel),
                     "processed_npz_dir": str(data), "outputs_dir": str(outputs),
                     "postprocessing_dir": str(outputs / "postprocessing")}}

    tune(cfg, grid=grid_path, recall_tolerance=0.0)
    assert json.loads((outputs / "postprocessing" / "postprocessing_config.json").read_text())["selected"]["level"] == "PP0"

    (outputs / "postprocessing" / "postprocessing_config.json").unlink()
    tune(cfg, grid=grid_path, recall_tolerance=0.02)
    locked = json.loads((outputs / "postprocessing" / "postprocessing_config.json").read_text())
    assert locked["selected"] == {"level": "PP1", "threshold": 0.6}
    assert locked["recall_tolerance"] == pytest.approx(0.02)
    assert locked["min_gt_lesion_mm3"] == pytest.approx(50.0)

    # Verify prepare_truth_cache + score ignores tiny <50 mm3 GT dust specks in real_lesion_recall
    gt_with_dust = np.zeros((16, 16, 16), dtype=bool)
    gt_with_dust[2:7, 2:7, 2:7] = True   # 125 mm3 (>= 50 mm3)
    gt_with_dust[14, 14, 14] = True      # 1 mm3 (< 50 mm3 dust)
    pred_main_only = np.zeros_like(gt_with_dust)
    pred_main_only[2:7, 2:7, 2:7] = True
    tc = prepare_truth_cache(gt_with_dust, np.ones(3), 64.0, min_gt_lesion_mm3=50.0)
    sc = score(pred_main_only, gt_with_dust, np.ones(3), 64.0, truth_cache=tc)
    assert sc["gt_components"] == 2 and sc["detected_components"] == 1
    assert sc["gt_real_components"] == 1 and sc["detected_real_components"] == 1


def test_cross_os_manifest_signature_verification(tmp_path):
    import hashlib

    npz_dir = tmp_path / "npz"
    npz_dir.mkdir()
    splits_csv = tmp_path / "splits.csv"
    pd.DataFrame([{"patient_id": "case_a", "split": "val"}]).to_csv(splits_csv, index=False)

    cfg_win = {
        "paths": {
            "raw_images_dir": r"D:\Project\data\raw\images",
            "raw_expert_seg_dir": r"D:\Project\data\raw\segmentations\expert",
            "splits_metadata_csv": str(splits_csv),
            "processed_npz_dir": str(npz_dir),
        },
        "preprocessing": {"spacing": [1.0, 1.0, 1.0], "zscore_eps": 1e-8, "output_dtype": "float32", "val_ratio": 0.15},
    }
    manifest_obj = {
        "signature": preprocessing_signature(cfg_win),
        "processed": ["case_a"],
        "errors": {},
        "complete": True,
        "case_sha256": {"case_a": "abc123"},
    }
    (npz_dir / "manifest.json").write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

    # Simulate Colab Linux manifest hash computed from identical case hashes with Linux raw paths
    colab_manifest = json.loads(json.dumps(manifest_obj))
    colab_manifest["signature"]["raw_images_dir"] = "/content/drive/MyDrive/CS406-IPA/data/raw/images"
    colab_manifest["signature"]["raw_expert_seg_dir"] = "/content/drive/MyDrive/CS406-IPA/data/raw/segmentations/expert"
    colab_sig = hashlib.sha256(json.dumps(colab_manifest, indent=2).encode("utf-8")).hexdigest()

    ref_paths = {
        "raw_images_dir": "/content/drive/MyDrive/CS406-IPA/data/raw/images",
        "raw_expert_seg_dir": "/content/drive/MyDrive/CS406-IPA/data/raw/segmentations/expert",
    }
    assert manifest_matches_signature(cfg_win, colab_sig, ref_paths)
    assert not manifest_matches_signature(cfg_win, "deadbeef" * 8, ref_paths)

    # Mutating a single case checksum must still fail verification
    tampered = json.loads(json.dumps(manifest_obj))
    tampered["case_sha256"]["case_a"] = "tampered"
    (npz_dir / "manifest.json").write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    assert not manifest_matches_signature(cfg_win, colab_sig, ref_paths)

