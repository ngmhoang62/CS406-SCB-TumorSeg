"""Binary Dice and symmetric 95th percentile surface Hausdorff distance."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def _surface_points(mask, spacing_zyx):
    """Return 6-connected binary surface coordinates scaled to physical mm."""
    structure = ndimage.generate_binary_structure(3, 1)
    surface = mask ^ ndimage.binary_erosion(mask, structure)
    return np.argwhere(surface).astype(np.float64) * np.asarray(spacing_zyx, dtype=np.float64)


def prepare_truth_surface_cache(truth, spacing_zyx=(1.0, 1.0, 1.0)):
    """Precompute ground-truth surface points and cKDTree for repeated HD95 evaluations."""
    truth_mask = np.asarray(truth, dtype=bool)
    if not truth_mask.any():
        return None
    true_pts = _surface_points(truth_mask, spacing_zyx)
    return true_pts, cKDTree(true_pts)


def segmentation_metrics(prediction, truth, spacing_zyx=(1.0, 1.0, 1.0), *, truth_surface_cache=None):
    prediction, truth = np.asarray(prediction, dtype=bool), np.asarray(truth, dtype=bool)
    if prediction.shape != truth.shape or prediction.ndim != 3:
        raise ValueError("Prediction and truth must have the same 3D shape")
    denominator = int(prediction.sum()) + int(truth.sum())
    dice = 1.0 if denominator == 0 else 2 * np.count_nonzero(prediction & truth) / denominator
    if not prediction.any() and not truth.any():
        return {"dice": dice, "hd95_mm": 0.0}
    if not prediction.any() or not truth.any():
        return {"dice": dice, "hd95_mm": float("inf")}
    pred_pts = _surface_points(prediction, spacing_zyx)
    if truth_surface_cache is None:
        true_pts, true_tree = prepare_truth_surface_cache(truth, spacing_zyx)
    else:
        true_pts, true_tree = truth_surface_cache
    to_truth, _ = true_tree.query(pred_pts, k=1)
    to_pred, _ = cKDTree(pred_pts).query(true_pts, k=1)
    hd95 = max(float(np.percentile(to_truth, 95)), float(np.percentile(to_pred, 95)))
    return {"dice": float(dice), "hd95_mm": hd95}
