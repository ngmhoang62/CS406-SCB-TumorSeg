"""Boundary labels derived from full-resolution expert masks before patch crops."""

import numpy as np
from scipy import ndimage


def boundary_from_mask(mask, radius=1):
    """Morphological gradient with an inner/outer band and replicated scan edges.

    Input and output have shape (1,D,H,W). Radius is measured in voxels of the
    preprocessed 1 mm grid. Full-scan labels avoid artificial patch-cut edges.
    """
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
        raise ValueError("boundary radius must be a positive integer")
    mask = np.asarray(mask)
    if mask.ndim != 4 or mask.shape[0] != 1 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Boundary labels require a binary mask (1,D,H,W)")
    binary = mask[0].astype(np.uint8, copy=False)
    nz = np.nonzero(binary)
    if nz[0].size == 0 or nz[0].size == binary.size:
        return np.zeros((1, *binary.shape), dtype=np.uint8)
    z0 = max(0, int(nz[0].min()) - radius)
    z1 = min(binary.shape[0], int(nz[0].max()) + radius + 1)
    y0 = max(0, int(nz[1].min()) - radius)
    y1 = min(binary.shape[1], int(nz[1].max()) + radius + 1)
    x0 = max(0, int(nz[2].min()) - radius)
    x1 = min(binary.shape[2], int(nz[2].max()) + radius + 1)
    sub = binary[z0:z1, y0:y1, x0:x1]
    size = 2 * radius + 1
    dilated = ndimage.maximum_filter(sub, size=size, mode="nearest")
    eroded = ndimage.minimum_filter(sub, size=size, mode="nearest")
    out = np.zeros((1, *binary.shape), dtype=np.uint8)
    out[0, z0:z1, y0:y1, x0:x1] = (dilated != eroded).astype(np.uint8)
    return out
