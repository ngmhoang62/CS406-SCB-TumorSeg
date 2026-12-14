"""Connected-component post-processing on z,y,x probability volumes."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def _component_surface_points(mask_crop, origin_zyx, spacing):
    """Extract 6-connected boundary points of a cropped component in physical mm."""
    s6 = ndi.generate_binary_structure(3, 1)
    surface = mask_crop ^ ndi.binary_erosion(mask_crop, s6)
    coords = np.argwhere(surface)
    coords += np.asarray(origin_zyx, dtype=coords.dtype)
    return coords.astype(np.float64) * spacing


def postprocess(probability, config, spacing_zyx=(1, 1, 1), bilateral=False):
    prob = np.asarray(probability)
    spacing = np.asarray(spacing_zyx, dtype=float)
    if prob.ndim != 3 or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Expected finite 3D probabilities between 0 and 1")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Spacing must contain three positive finite values")
    level = config["level"]
    if level not in {"PP0", "PP1", "PP2", "PP3"}:
        raise ValueError("Unknown post-processing level")
    if level == "PP3":
        for key, default in (("v_min", 0), ("v_sec", 150), ("alpha", 0.05), ("peak", 0.7), ("r_max", 50)):
            value = float(config.get(key, default))
            if not np.isfinite(value) or value < 0 or (key in {"peak", "alpha"} and value > 1):
                raise ValueError(f"Invalid {key}")
    structure = np.ones((3, 3, 3), dtype=bool)
    threshold = float(config.get("threshold", 0.5)) if level != "PP0" else 0.5
    low = float(config.get("low", threshold))
    high = float(config.get("high", threshold))
    if not 0 <= low <= high <= 1 or not 0 <= threshold <= 1:
        raise ValueError("Invalid threshold")
    mask = ndi.binary_propagation(prob >= high, structure=structure, mask=prob >= low) if low < high else prob >= threshold
    if level in {"PP0", "PP1"} or not mask.any():
        return mask
    labels, count = ndi.label(mask, structure)
    indices = np.arange(1, count + 1)
    volumes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * np.prod(spacing)
    mass = np.bincount(labels.ravel(), weights=prob.ravel(), minlength=count + 1)[1:]
    valid = indices[volumes >= float(config.get("v_min", 0))] if level == "PP3" else indices
    if not len(valid):
        valid = indices
    main = int(valid[np.argmax(mass[valid - 1])])
    selected = labels == main
    if level == "PP3":
        bounds = ndi.find_objects(labels)
        main_box = bounds[main - 1]
        main_crop = labels[main_box] == main
        main_origin = [s.start for s in main_box]
        main_x = float(np.mean(np.where(main_crop)[2]) + main_origin[2])
        midline = (prob.shape[2] - 1) / 2
        v_sec = float(config.get("v_sec", 150))
        alpha_vol = float(config.get("alpha", 0.05)) * volumes[main - 1]
        min_peak = float(config.get("peak", 0.7))
        r_max = float(config.get("r_max", 50))
        main_tree = None
        for component in indices:
            if component == main:
                continue
            i = component - 1
            if volumes[i] < v_sec or volumes[i] < alpha_vol:
                continue
            box = bounds[i]
            x_slice = box[2]
            same_side = (not bilateral or
                         (x_slice.stop - 1 <= midline if main_x <= midline else x_slice.start >= midline))
            if not same_side:
                continue
            comp_crop = labels[box] == component
            if float(prob[box][comp_crop].max()) < min_peak:
                continue
            if main_tree is None:
                main_tree = cKDTree(_component_surface_points(main_crop, main_origin, spacing))
            comp_pts = _component_surface_points(comp_crop, [s.start for s in box], spacing)
            min_dist = float(main_tree.query(comp_pts, k=1)[0].min())
            if min_dist <= r_max:
                selected[box] |= comp_crop
    return ndi.binary_fill_holes(selected)
