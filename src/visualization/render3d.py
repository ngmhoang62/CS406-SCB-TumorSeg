"""Marching-cubes surfaces of the expert mask over a predicted mask (voxels are 1 mm)."""

import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage.measure import marching_cubes

TRUTH_COLOR, PREDICTION_COLOR = "#2ca02c", "#d62728"


def union_box(masks, margin=8):
    """Slices covering every foreground voxel of all D,H,W masks."""
    union = np.any([np.asarray(mask, dtype=bool) for mask in masks], axis=0)
    if not union.any():
        return (slice(None),) * 3
    return tuple(slice(max(0, axis.min() - margin), axis.max() + margin + 1)
                 for axis in np.nonzero(union))


def surface(mask):
    """Return (vertices in x,y,z order, faces), or None for an empty mask."""
    if not mask.any():
        return None
    vertices, faces, _, _ = marching_cubes(np.pad(mask.astype(np.float32), 1), 0.5)
    return (vertices - 1)[:, ::-1], faces


def draw_surfaces(axis, truth, prediction, box):
    """Draw both translucent surfaces inside a shared box on a 3D axis."""
    truth, prediction = truth[box].astype(bool), prediction[box].astype(bool)
    for mask, color in ((truth, TRUTH_COLOR), (prediction, PREDICTION_COLOR)):
        mesh = surface(mask)
        if mesh is not None:
            vertices, faces = mesh
            axis.add_collection3d(Poly3DCollection(vertices[faces], facecolor=color,
                                                   edgecolor="none", alpha=0.35))
    depth, height, width = truth.shape
    axis.set(xlim=(0, width), ylim=(0, height), zlim=(0, depth),
             xticklabels=[], yticklabels=[], zticklabels=[])
    axis.set_box_aspect((width, height, depth))


def surface_legend():
    return [Patch(color=TRUTH_COLOR, alpha=0.5, label="Expert"),
            Patch(color=PREDICTION_COLOR, alpha=0.5, label="Prediction")]
