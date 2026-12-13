"""Tune post-processing on validation and apply a locked configuration."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import SimpleITK as sitk

from src.evaluation.metrics import segmentation_metrics
from src.evaluation.reporting import case_diagnostics, grouped_metrics
from src.postprocessing import postprocess
from src.utils.config import load_config


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def candidates():
    result = [{"level": "PP0"}]
    for threshold in (0.4, 0.5, 0.6):
        result.append({"level": "PP1", "threshold": threshold})
        result.append({"level": "PP2", "threshold": threshold})
        for radius in (40, 50, 60):
            result.append({"level": "PP3", "threshold": threshold, "v_min": 150,
                           "v_sec": 150, "alpha": 0.05, "peak": 0.7, "r_max": radius})
    result.extend({"level": "PP1", "low": low, "high": high}
                  for low, high in ((0.3, 0.5), (0.4, 0.6)))
    return result


def records(cfg, model, split):
    paths = cfg["paths"]
    splits = pd.read_csv(paths["splits_metadata_csv"])
    clinical = pd.read_excel(paths["clinical_excel"], sheet_name="dataset_info")
    for frame in (splits, clinical):
        frame["key"] = frame.patient_id.astype(str).str.strip().str.casefold()
        if frame.key.duplicated().any():
            raise ValueError("Duplicate patient ID")
    frame = splits.loc[splits.split == split].merge(
        clinical[["key", "bilateral_mri", "multifocal_cancer"]], on="key",
        how="left", validate="one_to_one")
    if frame.empty or frame.bilateral_mri.isna().any() or not frame.bilateral_mri.isin([0, 1]).all():
        raise ValueError("Missing cases or bilateral MRI metadata")
    root = Path(paths["outputs_dir"]) / f"{model}_IP3"
    source = root / split
    lock_path = source / "evaluation_config.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    quartile = lock["small_threshold_mm3"]
    expected = set(frame.patient_id.astype(str))
    actual = {p.name[:-12] for p in source.glob("*_prob.nii.gz")}
    if actual != expected:
        raise ValueError(f"{source} does not exactly cover the {split} split")
    for row in frame.to_dict("records"):
        case = str(row["patient_id"])
        image = sitk.ReadImage(str(source / f"{case}_prob.nii.gz"))
        if not np.allclose(np.asarray(image.GetDirection()).reshape(3, 3), np.diag([-1, -1, 1])):
            raise ValueError(f"Expected RAS-oriented image for {case}")
        prob = sitk.GetArrayFromImage(image).astype(np.float32)
        with np.load(Path(paths["processed_npz_dir"]) / f"{case}.npz", allow_pickle=False) as volume:
            truth = volume["mask"][0].astype(bool)
            spacing = volume["spacing"]
            if (prob.shape != truth.shape or not np.allclose(image.GetSpacing(), spacing)
                    or not np.allclose(image.GetOrigin(), volume["origin"])
                    or not np.allclose(image.GetDirection(), volume["direction"])):
                raise ValueError(f"Geometry mismatch for {case}")
        yield row, image, prob, truth, spacing, quartile, lock


def score(mask, truth, spacing, quartile):
    return {**segmentation_metrics(mask, truth, spacing[::-1]),
            **case_diagnostics(mask, truth, spacing, quartile)}


def aggregate(rows):
    frame = pd.DataFrame(rows)
    hd = frame.hd95_mm.to_numpy()
    finite = hd[np.isfinite(hd)]
    positives = frame.loc[~frame.gt_empty]
    lesions = frame.gt_components.sum()
    multi = frame.loc[frame.multifocal_cancer == 1]
    return {"cases": len(frame), "dice": frame.dice.mean(),
            "hd95_finite": float(finite.mean()) if len(finite) else float("inf"),
            "hd95_inf_cases": int(np.isinf(hd).sum()),
            "fp_components_per_case": frame.fp_components.mean(),
            "lesion_recall": frame.detected_components.sum() / lesions if lesions else float("nan"),
            "multifocal_lesion_recall": multi.detected_components.sum() / multi.gt_components.sum()
            if multi.gt_components.sum() else float("nan"),
            "empty_prediction_rate": positives.pred_empty.mean()}


def tune(cfg, grid=None):
    paths = cfg["paths"]
    output = Path(paths.get("postprocessing_dir", Path(paths["outputs_dir"]).parent / "postprocessing"))
    lock_path = output / "postprocessing_config.json"
    if lock_path.exists():
        raise FileExistsError("Selection is already locked")
    configs = candidates() if grid is None else json.loads(Path(grid).read_text(encoding="utf-8"))
    if not isinstance(configs, list) or not configs or configs[0] != {"level": "PP0"}:
        raise ValueError("Grid must be a JSON list beginning with PP0")
    for config in configs:
        postprocess(np.zeros((2, 2, 2), dtype=np.float32), config)
    all_scores = {m: [[] for _ in configs] for m in ("M2", "M1")}
    source_hashes = {}
    validation_locks = []
    for model in ("M1", "M2", "M3"):
        root = Path(paths["outputs_dir"]) / f"{model}_IP3" / "val"
        source_hashes[model] = digest(root / "evaluation_config.json")
        validation_locks.append(json.loads((root / "evaluation_config.json").read_text(encoding="utf-8")))
    for key in ("data_signature", "ip", "threshold", "patch_size", "overlap", "small_threshold_mm3"):
        if any(lock[key] != validation_locks[0][key] for lock in validation_locks[1:]):
            raise ValueError(f"Validation protocols differ: {key}")
    for model in all_scores:
        root = Path(paths["outputs_dir"]) / f"{model}_IP3" / "val"
        for row, image, prob, truth, spacing, quartile, lock in records(cfg, model, "val"):
            for i, config in enumerate(configs):
                prediction = postprocess(prob, config, spacing[::-1], bool(row["bilateral_mri"]))
                all_scores[model][i].append({**score(prediction, truth, spacing, quartile),
                                             "multifocal_cancer": row["multifocal_cancer"]})
            print(f"{model} {row['patient_id']}", flush=True)
    summary = []
    for model, lists in all_scores.items():
        for i, values in enumerate(lists):
            summary.append({"model": model, "config_id": i, "config": json.dumps(configs[i], sort_keys=True),
                            **aggregate(values)})
    table = pd.DataFrame(summary)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "val_ablation.csv", index=False)
    eligible = set(range(1, len(configs)))
    for model in all_scores:
        group = table[table.model == model].set_index("config_id")
        base = group.loc[0]
        eligible &= {i for i in eligible if
                     group.loc[i, "dice"] > base["dice"] and
                     group.loc[i, "hd95_finite"] < base["hd95_finite"] and
                     group.loc[i, "hd95_inf_cases"] <= base["hd95_inf_cases"] and
                     group.loc[i, "fp_components_per_case"] < base["fp_components_per_case"] and
                     group.loc[i, "empty_prediction_rate"] <= base["empty_prediction_rate"] and
                     np.isfinite(group.loc[i, "multifocal_lesion_recall"]) and
                     group.loc[i, "multifocal_lesion_recall"] >= base["multifocal_lesion_recall"]}
    selected = max(eligible, key=lambda i: table[(table.model == "M2") & (table.config_id == i)].dice.iloc[0]) if eligible else 0
    lock = {"schema": 1, "selected": configs[selected], "config_id": selected,
            "selection_split": "val", "source_locks_sha256": source_hashes,
            "clinical_sha256": digest(paths["clinical_excel"]), "split_sha256": digest(paths["splits_metadata_csv"]),
            "ablation_sha256": digest(output / "val_ablation.csv")}
    lock_path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(json.dumps(lock, indent=2))


def apply(cfg, model, split):
    paths = cfg["paths"]
    lock_path = Path(paths.get("postprocessing_dir", Path(paths["outputs_dir"]).parent / "postprocessing")) / "postprocessing_config.json"
    selection = json.loads(lock_path.read_text(encoding="utf-8"))
    if selection.get("selection_split") != "val" or selection["split_sha256"] != digest(paths["splits_metadata_csv"]) or selection["clinical_sha256"] != digest(paths["clinical_excel"]):
        raise ValueError("Selection provenance does not match the current data")
    val_lock = Path(paths["outputs_dir"]) / f"{model}_IP3" / "val" / "evaluation_config.json"
    if digest(val_lock) != selection["source_locks_sha256"][model] or digest(lock_path.parent / "val_ablation.csv") != selection["ablation_sha256"]:
        raise ValueError("Validation evidence changed after locking")
    source = Path(paths["outputs_dir"]) / f"{model}_IP3" / split
    destination = source.parent / f"{split}_postprocessed"
    source_lock = json.loads((source / "evaluation_config.json").read_text(encoding="utf-8"))
    val_config = json.loads(val_lock.read_text(encoding="utf-8"))
    for key in ("checkpoint_sha256", "ip", "data_signature", "threshold", "patch_size", "overlap"):
        if source_lock[key] != val_config[key]:
            raise ValueError(f"Source differs from the locked validation checkpoint or protocol: {key}")
    lock = {**source_lock, "postprocessing_sha256": digest(lock_path), "postprocessing": selection["selected"]}
    target_lock = destination / "evaluation_config.json"
    if target_lock.exists() and json.loads(target_lock.read_text(encoding="utf-8")) != lock:
        raise ValueError("Output directory belongs to a different evaluation")
    destination.mkdir(parents=True, exist_ok=True)
    target_lock.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    rows = []
    for row, image, prob, truth, spacing, quartile, _ in records(cfg, model, split):
        mask = postprocess(prob, selection["selected"], spacing[::-1], bool(row["bilateral_mri"]))
        output = sitk.GetImageFromArray(mask.astype(np.uint8))
        output.CopyInformation(image)
        sitk.WriteImage(output, str(destination / f"{row['patient_id']}_mask.nii.gz"))
        rows.append({"patient_id": row["patient_id"], "dataset": row["dataset"],
                     **score(mask, truth, spacing, quartile)})
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / "metrics.csv", index=False)
    for key, name in (("dataset", "cohort"), ("size_group", "size")):
        grouped_metrics(frame, key).to_csv(destination / f"metrics_by_{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    tuning = sub.add_parser("tune-val")
    tuning.add_argument("--grid", type=Path, help="Optional JSON list of candidate configurations, starting with PP0")
    process = sub.add_parser("apply")
    process.add_argument("--model", choices=["M1", "M2", "M3"], required=True)
    process.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "tune-val":
        tune(cfg, args.grid)
    else:
        apply(cfg, args.model, args.split)


if __name__ == "__main__":
    main()
