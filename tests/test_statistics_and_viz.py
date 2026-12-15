"""Phase 4 statistics tables and report figures on small synthetic data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

from scripts import compare_experiments, generate_figures, run_statistical_analysis
from src.engine.inference import write_prediction
from src.evaluation import statistics
from src.evaluation.metrics import segmentation_metrics
from src.evaluation.reporting import case_diagnostics
from src.visualization import figures

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (24, 48, 64)


def metrics_frame(dice, hd95, **columns):
    count = len(dice)
    base = {"patient_id": [f"p{i:02d}" for i in range(count)], "dataset": ["A", "B"] * (count // 2),
            "dice": dice, "hd95_mm": hd95, "size_group": ["small", "other"] * (count // 2),
            "gt_empty": [False] * count, "pred_empty": [d == 0 for d in dice],
            "fp_components": [1] * count, "gt_components": [2] * count,
            "detected_components": [1] * count}
    return pd.DataFrame({**base, **columns})


def test_summary_median_iqr_and_infinite_hd95():
    frame = metrics_frame([0.0, 0.5, 0.7, 0.9], [np.inf, 2.0, 4.0, 6.0])
    result = statistics.summarize(frame)
    assert result["dice_median"] == pytest.approx(0.6)
    assert (result["dice_q1"], result["dice_q3"]) == pytest.approx((0.375, 0.75))
    assert result["dice_sd"] == pytest.approx(np.std(frame.dice, ddof=1))
    assert result["hd95_finite_mean"] == pytest.approx(4.0)
    assert (result["hd95_inf_cases"], result["hd95_finite_cases"]) == (1, 3)
    assert result["empty_prediction_rate"] == pytest.approx(0.25)
    assert result["lesion_recall"] == pytest.approx(0.5)


def test_wilcoxon_matches_scipy_and_skips_non_finite_pairs():
    control = np.array([0.1, 0.4, 0.5, 0.6, 0.7, 0.8, np.inf])
    candidate = np.array([0.2, 0.6, 0.4, 0.9, 0.75, 0.95, np.inf])
    p, n = statistics.wilcoxon_p(control, candidate)
    assert n == 6 and p == pytest.approx(wilcoxon(candidate[:6] - control[:6]).pvalue)
    assert statistics.wilcoxon_p(control, control) == (1.0, 6)
    assert statistics.wilcoxon_p([np.inf], [1.0])[1] == 0


def test_bootstrap_matches_compare_experiments(tmp_path):
    rng = np.random.default_rng(0)
    frames = [metrics_frame(list(rng.uniform(size=20)), list(rng.uniform(1, 9, 20))) for _ in range(2)]
    folders = []
    for name, frame in zip(("control", "candidate"), frames):
        folder = tmp_path / name / "val"
        folder.mkdir(parents=True)
        frame.to_csv(folder / "metrics.csv", index=False)
        lock = {"threshold": .5, "patch_size": [96] * 3, "overlap": .5, "data_signature": "x", "ip": "IP3"}
        (folder / "evaluation_config.json").write_text(json.dumps(lock))
        (folder.parent / "resolved_experiment.json").write_text(json.dumps({"provenance": {"seed": 42}}))
        folders.append(folder)
    _, reference = compare_experiments.comparison(*folders)
    result = statistics.paired_test(*frames)
    assert result["mean_delta_dice"] == pytest.approx(reference["mean_delta_dice"])
    assert (result["ci_low"], result["ci_high"]) == pytest.approx((reference["ci_low"], reference["ci_high"]))


def test_metadata_join_keeps_every_patient_exactly_once():
    splits_csv = ROOT / "data/splits/splits_metadata.csv"
    metadata = statistics.load_metadata(ROOT / "data/raw/clinical_and_imaging_info.xlsx", splits_csv)
    splits = pd.read_csv(splits_csv)
    assert len(metadata) == len(splits) == 1480 and metadata.patient_id.is_unique
    assert not metadata[[*statistics.AXES[2:]]].isna().any().any()
    test = splits[splits.split == "test"]
    metrics = metrics_frame([0.5] * 300, [1.0] * 300).assign(patient_id=test.patient_id.to_numpy())
    joined = statistics.attach_metadata(metrics, metadata)
    assert joined.patient_id.tolist() == metrics.patient_id.tolist()
    with pytest.raises(ValueError, match="No metadata"):
        statistics.attach_metadata(metrics.assign(patient_id=metrics.patient_id + "_x"), metadata)


def test_loading_rejects_duplicates_and_partial_evaluations(tmp_path):
    frame = metrics_frame([0.5] * 4, [1.0] * 4)
    pd.concat([frame, frame]).to_csv(tmp_path / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="unique"):
        statistics.load_metrics(tmp_path)
    folder = tmp_path / "M1_IP3" / "test"
    folder.mkdir(parents=True)
    frame.to_csv(folder / "metrics.csv", index=False)
    with pytest.raises(ValueError, match="cover exactly"):
        run_statistical_analysis.load_runs(tmp_path, ["M1"], "IP3", "test", None, {"p00", "other"})


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A miniature Phase 4 tree: 8 test and 8 validation cases, 3 models, raw and post-processed."""
    root = tmp_path_factory.mktemp("phase4")
    rng = np.random.default_rng(42)
    splits, clinical, cases = [], [], {}
    for index in range(16):
        split = "test" if index < 8 else "val"
        case_id = f"{split}_{index:02d}"
        splits.append({"patient_id": case_id, "split": split, "dataset": ["DUKE", "ISPY2"][index % 2],
                       "tumor_subtype": ["Luminal", "Triple Negative"][index % 2]})
        clinical.append({"patient_id": case_id, "age": 35 + 3 * index, "multifocal_cancer": (index // 2) % 2,
                         "bilateral_mri": index % 2, "field_strength": 1.5, "manufacturer": "GE"})
        mask = np.zeros(SHAPE, dtype=np.uint8)
        mask[8:16, 12:22 + index % 4, 10:22] = 1
        pre = rng.normal(0, 0.3, SHAPE).astype(np.float32)
        post1 = pre + 2.0 * mask
        geometry = {"spacing": np.ones(3), "origin": np.zeros(3), "direction": np.eye(3).ravel()}
        cases[case_id] = (mask, geometry)
        (root / "npz").mkdir(exist_ok=True)
        np.savez(root / "npz" / f"{case_id}.npz", image=np.stack([post1, post1 - pre]),
                 mask=mask[None], **geometry)
    pd.DataFrame(splits).to_csv(root / "splits.csv", index=False)
    pd.DataFrame(clinical).to_excel(root / "clinical.xlsx", sheet_name="dataset_info", index=False)

    runs = root / "baseline"
    for model_index, model in enumerate(("M1", "M2", "M3")):
        for split in ("val", "test"):
            for processed in (False, True):
                folder = runs / f"{model}_IP3" / (split + "_postprocessed" * processed)
                folder.mkdir(parents=True)
                records = []
                for case_id, (mask, geometry) in cases.items():
                    if not case_id.startswith(split):
                        continue
                    probability = 0.9 * np.roll(mask, model_index + 1, axis=1).astype(np.float32)
                    probability[2:5, 38:44, 52:58] = 0.8   # distant false positive
                    prediction = (probability >= 0.5).astype(np.uint8)
                    if processed:
                        prediction[2:5, 38:44, 52:58] = 0
                    elif model == "M2":
                        write_prediction(probability, geometry, folder / f"{case_id}_prob.nii.gz")
                    write_prediction(prediction, geometry, folder / f"{case_id}_mask.nii.gz")
                    records.append({"patient_id": case_id,
                                    "dataset": "DUKE" if int(case_id[-2:]) % 2 == 0 else "ISPY2",
                                    **segmentation_metrics(prediction, mask),
                                    **case_diagnostics(prediction, mask, np.ones(3), 1000)})
                pd.DataFrame(records).to_csv(folder / "metrics.csv", index=False)

    names = [*generate_figures.INPUT_RUNS, "M2_IP3", "M3_IP3", generate_figures.CONTEXT_RUN,
             *generate_figures.VARIANT_RUNS.values()]
    for index, name in enumerate(names):
        folder = runs / name
        folder.mkdir(parents=True, exist_ok=True)
        epochs = np.arange(1, 11)
        pd.DataFrame({"epoch": epochs, "train_loss": 1 / epochs,
                      "val_dice": np.where(epochs % 5 == 0, 0.05 * epochs + index / 100, np.nan)}
                     ).to_csv(folder / "history.csv", index=False)
        (folder / "run_summary.json").write_text(
            json.dumps({"best_val_dice": 0.5 + index / 100, "best_epoch": 10}))
    (root / "postprocessing").mkdir()
    pd.DataFrame({"config": ["PP0", "PP2"], "dice": [0.70, 0.71]}).to_csv(
        root / "postprocessing" / "val_ablation.csv", index=False)
    (root / "postprocessing" / "postprocessing_config.json").write_text(json.dumps(
        {"selected": {"level": "PP3", "threshold": 0.5, "v_min": 150, "v_sec": 150, "alpha": 0.05,
                      "peak": 0.7, "r_max": 40}}))
    return root


def common_arguments(root):
    return ["--outputs-dir", str(root / "baseline"), "--clinical-excel", str(root / "clinical.xlsx"),
            "--splits-csv", str(root / "splits.csv")]


def test_analysis_cli_writes_every_table(project, tmp_path):
    run_statistical_analysis.main([*common_arguments(project), "--analysis-dir", str(tmp_path),
                                   "--postprocessing-dir", str(project / "postprocessing")])
    for name in ("table1_val_pp_ablation.csv", "table2_test_main.csv", "table3_test_subgroups.csv",
                 "paired_tests.csv", "summary_tables.md"):
        assert (tmp_path / name).stat().st_size > 0
    main = pd.read_csv(tmp_path / "table2_test_main.csv")
    assert len(main) == 6 and (main.cases == 8).all()
    paired = pd.read_csv(tmp_path / "paired_tests.csv")
    assert len(paired) == 9 and paired[["ci_low", "ci_high", "wilcoxon_p_dice"]].notna().all().all()
    post = paired[(paired.control == "M2 Raw") & (paired.candidate == "M2 PP")].iloc[0]
    assert post.mean_delta_dice > 0 and post.mean_delta_hd95_mm < 0
    subgroups = pd.read_csv(tmp_path / "table3_test_subgroups.csv")
    assert set(subgroups.axis) == set(statistics.AXES)
    text = (tmp_path / "summary_tables.md").read_text(encoding="utf-8")
    assert "95% CI" in text and "Table 1" in text


def test_figure_cli_renders_all_six(project, tmp_path):
    generate_figures.main([*common_arguments(project), "--npz-dir", str(project / "npz"),
                           "--figures-dir", str(tmp_path), "--strict"])
    for name in generate_figures.NAMES:
        assert (tmp_path / f"{name}.png").stat().st_size > 0


def test_figure5_uses_the_locked_postprocessing(project, tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(figures, "figure5_postprocessing", lambda cases, path: drawn.extend(cases) or path)
    generate_figures.main([*common_arguments(project), "--npz-dir", str(project / "npz"),
                           "--figures-dir", str(tmp_path), "--only", "fig5"])
    masks = drawn[0]["masks"]
    assert list(masks) == ["PP0 raw", "PP2 LCC", "PP3 (selected)"]
    assert masks["PP0 raw"][3, 40, 55] and not masks["PP3 (selected)"][3, 40, 55]


def test_figure_cli_reports_missing_inputs(tmp_path):
    args = generate_figures.parse_args(["--outputs-dir", str(tmp_path / "none"),
                                        "--npz-dir", str(tmp_path / "none"),
                                        "--figures-dir", str(tmp_path)])
    created, skipped = generate_figures.generate(args)
    assert [path.name for path in created] == ["fig2_pipeline_overview.png"]
    assert set(skipped) == set(generate_figures.NAMES) - {"fig2_pipeline_overview"}


def test_error_map_case_selection_is_objective_and_distinct():
    frame = metrics_frame([0.9, 0.2, 0.8, 0.5, 0.7, 0.6], [1.0] * 6,
                          size_group=["other", "small", "other", "small", "other", "small"],
                          focality=["unifocal"] * 4 + ["multifocal"] * 2)
    chosen = generate_figures.select_error_map_cases(frame)
    assert len(chosen) == 4 and list(chosen)[-1] == "p01"
