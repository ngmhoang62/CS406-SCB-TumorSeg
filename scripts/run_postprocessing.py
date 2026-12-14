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

from scipy import ndimage as ndi

from src.evaluation.metrics import prepare_truth_surface_cache, segmentation_metrics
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


def is_ras_direction(direction):
    """Accept RAS-oriented scans including slight gantry obliquity (e.g. DUKE_001)."""
    mat = np.asarray(direction, dtype=float).reshape(3, 3)
    return bool(np.all(np.diag(mat) * np.array([-1.0, -1.0, 1.0]) > 0.9))


def prepare_truth_cache(truth, spacing, quartile, min_gt_lesion_mm3=50.0):
    """Precompute ground-truth surface KD-tree and connected components once per case."""
    t = np.asarray(truth, dtype=bool)
    tl, ngt = ndi.label(t, np.ones((3, 3, 3), dtype=bool))
    voxel_vol = float(np.prod(spacing))
    volume = float(t.sum() * voxel_vol)
    if ngt > 0:
        counts = np.bincount(tl.ravel(), minlength=ngt + 1)[1:] * voxel_vol
        real_ids = np.where(counts >= float(min_gt_lesion_mm3))[0] + 1
        if len(real_ids) == 0:
            real_ids = np.arange(1, ngt + 1)
        keep = np.zeros(ngt + 1, dtype=bool)
        keep[real_ids] = True
        real_labels = np.where(keep[tl], tl, 0)
        ngt_real = int(len(real_ids))
    else:
        real_labels = tl
        ngt_real = 0
    return {
        "surface_cache": prepare_truth_surface_cache(t, spacing[::-1]),
        "diag_cache": {
            "labels": tl,
            "ngt": ngt,
            "real_labels": real_labels,
            "ngt_real": ngt_real,
            "gt_volume_mm3": volume,
            "size_group": "small" if volume <= quartile else "other",
            "gt_empty": not t.any(),
        },
    }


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
        if not is_ras_direction(image.GetDirection()):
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


def score(mask, truth, spacing, quartile, truth_cache=None):
    if truth_cache is None:
        return {**segmentation_metrics(mask, truth, spacing[::-1]),
                **case_diagnostics(mask, truth, spacing, quartile)}
    p = np.asarray(mask, dtype=bool)
    t = np.asarray(truth, dtype=bool)
    metrics = segmentation_metrics(p, t, spacing[::-1], truth_surface_cache=truth_cache["surface_cache"])
    dc = truth_cache["diag_cache"]
    pl, npred = ndi.label(p, np.ones((3, 3, 3), dtype=bool))
    overlap = p & t
    ngt = dc["ngt"]
    matched_gt = len(np.unique(dc["labels"][overlap]))
    detected_real = int(np.count_nonzero(np.unique(dc["real_labels"][overlap])))
    return {
        **metrics,
        "gt_volume_mm3": dc["gt_volume_mm3"],
        "size_group": dc["size_group"],
        "gt_empty": dc["gt_empty"],
        "pred_empty": not p.any(),
        "fp_components": npred - len(np.unique(pl[overlap])),
        "gt_components": ngt,
        "detected_components": matched_gt,
        "gt_real_components": dc["ngt_real"],
        "detected_real_components": detected_real,
        "lesion_recall": matched_gt / ngt if ngt else float("nan"),
    }


def aggregate(rows):
    frame = pd.DataFrame(rows)
    hd = frame.hd95_mm.to_numpy()
    finite = hd[np.isfinite(hd)]
    positives = frame.loc[~frame.gt_empty]
    lesions = frame.gt_components.sum()
    real_lesions = frame.gt_real_components.sum()
    multi = frame.loc[frame.multifocal_cancer == 1]
    return {"cases": len(frame), "dice": frame.dice.mean(),
            "hd95_finite": float(finite.mean()) if len(finite) else float("inf"),
            "hd95_inf_cases": int(np.isinf(hd).sum()),
            "fp_components_per_case": frame.fp_components.mean(),
            "lesion_recall": frame.detected_components.sum() / lesions if lesions else float("nan"),
            "multifocal_lesion_recall": multi.detected_components.sum() / multi.gt_components.sum()
            if multi.gt_components.sum() else float("nan"),
            "real_lesion_recall": frame.detected_real_components.sum() / real_lesions if real_lesions else float("nan"),
            "multifocal_real_lesion_recall": multi.detected_real_components.sum() / multi.gt_real_components.sum()
            if multi.gt_real_components.sum() else float("nan"),
            "empty_prediction_rate": positives.pred_empty.mean()}


def select_candidate(table, configs, models=("M2", "M1"), recall_tolerance=None):
    """Select the best candidate improving Dice, HD95, and FP on every model without extra inf/empty cases.

    When recall_tolerance is None (default), candidates are not penalized against noisy PP0 recall;
    instead, PP3 candidates must preserve multifocal_real_lesion_recall at least as well as LCC (PP2)
    at the same threshold when present in the grid.
    """
    eligible = set(range(1, len(configs)))
    for model in models:
        group = table[table.model == model].set_index("config_id")
        base = group.loc[0]
        pp2_by_thr = {}
        for idx, cfg_item in enumerate(configs):
            if cfg_item.get("level") == "PP2":
                pp2_by_thr[float(cfg_item.get("threshold", 0.5))] = group.loc[idx, "multifocal_real_lesion_recall"]
        keep = set()
        for i in eligible:
            if not (
                group.loc[i, "dice"] > base["dice"]
                and group.loc[i, "hd95_finite"] < base["hd95_finite"]
                and group.loc[i, "hd95_inf_cases"] <= base["hd95_inf_cases"]
                and group.loc[i, "fp_components_per_case"] < base["fp_components_per_case"]
                and group.loc[i, "empty_prediction_rate"] <= base["empty_prediction_rate"]
                and np.isfinite(group.loc[i, "multifocal_real_lesion_recall"])
            ):
                continue
            if recall_tolerance is not None:
                if group.loc[i, "multifocal_real_lesion_recall"] < base["multifocal_real_lesion_recall"] - recall_tolerance:
                    continue
            elif configs[i].get("level") == "PP3":
                thr = float(configs[i].get("threshold", 0.5))
                if thr in pp2_by_thr and group.loc[i, "multifocal_real_lesion_recall"] < pp2_by_thr[thr]:
                    continue
            keep.add(i)
        eligible = keep
    if not eligible:
        return 0
    return max(eligible, key=lambda i: table[(table.model == "M2") & (table.config_id == i)].dice.iloc[0])


def tune(cfg, grid=None, recall_tolerance=None, min_gt_lesion_mm3=50.0, from_ablation=False):
    if recall_tolerance is not None and recall_tolerance < 0:
        raise ValueError("recall_tolerance must be non-negative")
    if min_gt_lesion_mm3 < 0:
        raise ValueError("min_gt_lesion_mm3 must be non-negative")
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
    ablation_path = output / "val_ablation.csv"
    if from_ablation:
        if not ablation_path.is_file():
            raise FileNotFoundError(f"Missing {ablation_path}")
        table = pd.read_csv(ablation_path)
    else:
        for model in all_scores:
            for row, image, prob, truth, spacing, quartile, lock in records(cfg, model, "val"):
                t_cache = prepare_truth_cache(truth, spacing, quartile, min_gt_lesion_mm3=min_gt_lesion_mm3)
                for i, config in enumerate(configs):
                    prediction = postprocess(prob, config, spacing[::-1], bool(row["bilateral_mri"]))
                    all_scores[model][i].append({**score(prediction, truth, spacing, quartile, truth_cache=t_cache),
                                                 "multifocal_cancer": row["multifocal_cancer"]})
                print(f"{model} {row['patient_id']}", flush=True)
        summary = []
        for model, lists in all_scores.items():
            for i, values in enumerate(lists):
                summary.append({"model": model, "config_id": i, "config": json.dumps(configs[i], sort_keys=True),
                                **aggregate(values)})
        table = pd.DataFrame(summary)
        output.mkdir(parents=True, exist_ok=True)
        table.to_csv(ablation_path, index=False)
    selected = select_candidate(table, configs, models=("M2", "M1"), recall_tolerance=recall_tolerance)
    lock = {"schema": 1, "selected": configs[selected], "config_id": selected,
            "selection_split": "val",
            "selection_rule": "vs_pp2_multifocal" if recall_tolerance is None else "vs_pp0_tolerance",
            "recall_tolerance": None if recall_tolerance is None else float(recall_tolerance),
            "min_gt_lesion_mm3": float(min_gt_lesion_mm3),
            "source_locks_sha256": source_hashes,
            "clinical_sha256": digest(paths["clinical_excel"]), "split_sha256": digest(paths["splits_metadata_csv"]),
            "ablation_sha256": digest(ablation_path)}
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
    tuning.add_argument("--recall-tolerance", type=float, default=None,
                        help="Optional max allowed drop in multifocal_real_lesion_recall vs PP0 (default: None, compare PP3 >= PP2)")
    tuning.add_argument("--min-gt-lesion-mm3", type=float, default=50.0,
                        help="Minimum GT connected-component volume (mm^3) counted in real_lesion_recall (default: 50.0)")
    tuning.add_argument("--from-ablation", action="store_true",
                        help="Lock selection directly from existing outputs/postprocessing/val_ablation.csv")
    process = sub.add_parser("apply")
    process.add_argument("--model", choices=["M1", "M2", "M3"], required=True)
    process.add_argument("--split", choices=["val", "test"], required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.command == "tune-val":
        tune(cfg, args.grid, recall_tolerance=args.recall_tolerance,
             min_gt_lesion_mm3=args.min_gt_lesion_mm3, from_ablation=args.from_ablation)
    else:
        apply(cfg, args.model, args.split)


if __name__ == "__main__":
    main()
