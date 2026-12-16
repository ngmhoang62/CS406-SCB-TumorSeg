"""Audit the PP3 geometric x-midpoint midline assumption on bilateral_mri cases."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def estimate_otsu_threshold(values: np.ndarray) -> float:
    """Compute 1D Otsu threshold on finite voxel intensities."""
    hist, bin_edges = np.histogram(values, bins=256)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    weight1 = np.cumsum(hist).astype(np.float64)
    weight2 = np.cumsum(hist[::-1])[::-1].astype(np.float64)
    mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1.0)
    mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1.0))[::-1]
    var_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(bin_centers[idx])


def analyze_case(patient_id: str, split: str, dataset: str, bilateral_cancer: int, npz_dir: Path) -> dict:
    path = npz_dir / f"{patient_id}.npz"
    with np.load(path, allow_pickle=False) as data:
        image = data["image"].astype(np.float32)
        mask = data["mask"][0] > 0
        spacing = data["spacing"].astype(np.float64)

    # Channel 0 is always Z(Post1) per IP_CHANNELS["IP1"] = [0]
    post = image[0]
    _, _, width = post.shape
    spacing_x = float(spacing[2])
    x_mid = (width - 1) / 2.0

    # Estimate body foreground mask on Post1 using Otsu threshold on 3D volume
    sub = post[::2, ::2, ::2].ravel()
    otsu = estimate_otsu_threshold(sub)
    fg = post > otsu
    fg_x_counts = fg.sum(axis=(0, 1))
    total_fg = int(fg_x_counts.sum())
    if total_fg > 0:
        x_coords = np.arange(width, dtype=np.float64)
        x_body_centroid = float((fg_x_counts * x_coords).sum() / total_fg)
        nonzero_x = np.where(fg_x_counts > 0)[0]
        x_body_bbox_mid = 0.5 * float(nonzero_x[0] + nonzero_x[-1])
    else:
        x_body_centroid = x_mid
        x_body_bbox_mid = x_mid

    offset_centroid_mm = abs(x_body_centroid - x_mid) * spacing_x
    offset_bbox_mm = abs(x_body_bbox_mid - x_mid) * spacing_x
    offset_centroid_pct = 100.0 * abs(x_body_centroid - x_mid) / width

    # Inspect GT components (26-connected)
    struct = np.ones((3, 3, 3), dtype=bool)
    labels, count = ndi.label(mask, structure=struct)
    voxel_vol_mm3 = float(np.prod(spacing))
    gt_vols = np.bincount(labels.ravel(), minlength=count + 1)[1:] * voxel_vol_mm3 if count > 0 else np.array([])

    # Determine bounding box of all GT and real GT (>= 50 mm^3)
    gt_x_coords = np.where(mask)[2]
    if gt_x_coords.size > 0:
        gt_x_min, gt_x_max = int(gt_x_coords.min()), int(gt_x_coords.max())
        gt_crosses_midline = bool(gt_x_min <= x_mid <= gt_x_max)
        if gt_crosses_midline:
            gt_dist_to_midline_mm = 0.0
        elif gt_x_max < x_mid:
            gt_dist_to_midline_mm = float((x_mid - gt_x_max) * spacing_x)
        else:
            gt_dist_to_midline_mm = float((gt_x_min - x_mid) * spacing_x)
    else:
        gt_crosses_midline = False
        gt_dist_to_midline_mm = float("nan")

    # Check real lesions (>= 50 mm^3) on both sides of x_mid
    real_left = 0
    real_right = 0
    real_crossing = 0
    if count > 0:
        boxes = ndi.find_objects(labels)
        for comp_id in range(1, count + 1):
            if gt_vols[comp_id - 1] < 50.0:
                continue
            x_sl = boxes[comp_id - 1][2]
            c_min, c_max = x_sl.start, x_sl.stop - 1
            if c_min <= x_mid <= c_max:
                real_crossing += 1
            elif c_max < x_mid:
                real_left += 1
            else:
                real_right += 1

    real_lesions_both_sides = bool((real_left > 0 and real_right > 0) or (real_crossing > 0 and (real_left > 0 or real_right > 0)))

    return {
        "patient_id": patient_id,
        "split": split,
        "dataset": dataset,
        "bilateral_breast_cancer": int(bilateral_cancer),
        "width_px": int(width),
        "spacing_x_mm": spacing_x,
        "x_mid_px": float(x_mid),
        "x_body_centroid_px": round(x_body_centroid, 2),
        "x_body_bbox_mid_px": round(x_body_bbox_mid, 2),
        "offset_centroid_mm": round(offset_centroid_mm, 2),
        "offset_bbox_mm": round(offset_bbox_mm, 2),
        "offset_centroid_pct": round(offset_centroid_pct, 2),
        "gt_crosses_midline": gt_crosses_midline,
        "gt_dist_to_midline_mm": round(gt_dist_to_midline_mm, 2),
        "real_left_count": int(real_left),
        "real_right_count": int(real_right),
        "real_crossing_count": int(real_crossing),
        "real_lesions_both_sides": real_lesions_both_sides,
    }


def main():
    clinical = pd.read_excel(PROJECT_ROOT / "data/raw/clinical_and_imaging_info.xlsx")
    splits = pd.read_csv(PROJECT_ROOT / "data/splits/splits_metadata.csv")
    merged = splits.merge(
        clinical[["patient_id", "bilateral_mri", "bilateral_breast_cancer"]],
        on="patient_id",
        how="left",
    )
    target = merged[merged["split"].isin(["val", "test"]) & (merged["bilateral_mri"] == 1)].copy()
    npz_dir = PROJECT_ROOT / "data/processed/full_volume_v1"

    rows = []
    for row in target.itertuples(index=False):
        cancer = 0 if pd.isna(row.bilateral_breast_cancer) else int(row.bilateral_breast_cancer)
        rows.append(analyze_case(row.patient_id, row.split, row.dataset, cancer, npz_dir))

    audit_df = pd.DataFrame(rows)
    out_dir = PROJECT_ROOT / "outputs/analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "midline_geometry_audit.csv"
    audit_df.to_csv(csv_path, index=False)

    summary = {}
    for split_name, grp in [("all_val_test", audit_df), ("val", audit_df[audit_df["split"] == "val"]), ("test", audit_df[audit_df["split"] == "test"])]:
        summary[split_name] = {
            "n_bilateral_mri": int(len(grp)),
            "datasets": grp["dataset"].value_counts().to_dict(),
            "offset_centroid_mm_mean": round(float(grp["offset_centroid_mm"].mean()), 2),
            "offset_centroid_mm_median": round(float(grp["offset_centroid_mm"].median()), 2),
            "offset_centroid_mm_p95": round(float(np.percentile(grp["offset_centroid_mm"], 95)), 2),
            "offset_centroid_mm_max": round(float(grp["offset_centroid_mm"].max()), 2),
            "offset_gt_20mm_cases": int((grp["offset_centroid_mm"] > 20.0).sum()),
            "offset_gt_30mm_cases": int((grp["offset_centroid_mm"] > 30.0).sum()),
            "gt_crosses_midline_cases": int(grp["gt_crosses_midline"].sum()),
            "gt_within_10mm_of_midline": int((grp["gt_dist_to_midline_mm"] <= 10.0).sum()),
            "real_lesions_both_sides_cases": int(grp["real_lesions_both_sides"].sum()),
            "bilateral_breast_cancer_label_1": int((grp["bilateral_breast_cancer"] == 1).sum()),
            "real_both_sides_patient_ids": grp.loc[grp["real_lesions_both_sides"], "patient_id"].tolist(),
            "gt_crossing_patient_ids": grp.loc[grp["gt_crosses_midline"], "patient_id"].tolist(),
            "largest_offset_cases": grp.sort_values("offset_centroid_mm", ascending=False)[
                ["patient_id", "split", "dataset", "offset_centroid_mm", "offset_centroid_pct", "gt_dist_to_midline_mm"]
            ].head(5).to_dict(orient="records"),
        }

    json_path = out_dir / "midline_geometry_audit.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
