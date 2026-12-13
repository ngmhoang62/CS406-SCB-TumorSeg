"""Connected-component post-processing on z,y,x probability volumes."""

import numpy as np
from scipy import ndimage as ndi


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
        distance = ndi.distance_transform_edt(~selected, sampling=spacing)
        main_x = np.mean(np.where(selected)[2])
        midline = (prob.shape[2] - 1) / 2
        peaks = np.asarray(ndi.maximum(prob, labels=labels, index=indices))
        distances = np.asarray(ndi.minimum(distance, labels=labels, index=indices))
        bounds = ndi.find_objects(labels)
        for component in indices:
            i = component - 1
            x_slice = bounds[i][2]
            same_side = (not bilateral or
                         (x_slice.stop - 1 <= midline if main_x <= midline else x_slice.start >= midline))
            if (volumes[i] >= float(config.get("v_sec", 150))
                    and volumes[i] >= float(config.get("alpha", 0.05)) * volumes[main - 1]
                    and peaks[i] >= float(config.get("peak", 0.7))
                    and distances[i] <= float(config.get("r_max", 50)) and same_side):
                selected |= labels == component
    return ndi.binary_fill_holes(selected)
