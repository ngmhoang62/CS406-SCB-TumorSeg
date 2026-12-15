"""The six report figures. Functions take in-memory data; scripts/generate_figures.py loads it.

Volumes are D,H,W arrays on the 1 mm grid and `image` is the two-channel IP3 tensor
[Z(Post1), Z(Post1) - Z(Pre)].
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Patch
from matplotlib.ticker import ScalarFormatter
from scipy import ndimage
from skimage.filters import threshold_otsu

from .render3d import draw_surfaces, surface_legend, union_box

DPI = 300
TP_COLOR, FP_COLOR, FN_COLOR = (0.17, 0.75, 0.17), (0.90, 0.10, 0.10), (1.0, 0.85, 0.0)
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def _save(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def best_slice(mask):
    """Axial index with the largest expert area."""
    areas = np.asarray(mask, dtype=bool).sum(axis=(1, 2))
    return int(areas.argmax()) if areas.any() else len(areas) // 2


def square_crop(mask2d, margin=24, minimum=96):
    """Square window around the foreground, kept inside the image where possible."""
    height, width = mask2d.shape
    rows, columns = np.nonzero(mask2d)
    if not len(rows):
        return slice(0, height), slice(0, width)
    size = max(np.ptp(rows), np.ptp(columns)) + 1 + 2 * margin
    size = max(size, minimum)
    slices = []
    for values, limit in ((rows, height), (columns, width)):
        side = min(size, limit)
        start = int(np.clip((values.min() + values.max() + 1 - side) // 2, 0, limit - side))
        slices.append(slice(start, start + side))
    return tuple(slices)


def _show(axis, image, title="", **options):
    options.setdefault("cmap", "gray")
    shown = axis.imshow(image, origin="lower", interpolation="nearest", **options)
    axis.set_title(title, fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    return shown


def _contour(axis, mask2d, color, width=1.0):
    if mask2d.any() and not mask2d.all():
        axis.contour(mask2d.astype(float), levels=[0.5], colors=[color], linewidths=width)


def _window(volume, mask):
    """Display range that keeps texture inside bright tumors instead of clipping it to white."""
    low, high = np.percentile(volume[::2, ::2, ::2], [1, 99.5])
    if mask.any():
        high = max(high, np.percentile(volume[mask], 95))
    return {"vmin": float(low), "vmax": float(max(high, low + 1e-6))}


def error_overlay(prediction, truth):
    """RGBA layer: TP green, FP red, FN yellow."""
    prediction, truth = prediction.astype(bool), truth.astype(bool)
    layer = np.zeros((*truth.shape, 4))
    for region, color in ((prediction & truth, TP_COLOR), (prediction & ~truth, FP_COLOR),
                          (~prediction & truth, FN_COLOR)):
        layer[region] = (*color, 0.6)
    return layer


# Figure 1 -------------------------------------------------------------------

def tissue_and_tumor(volume, tumor, reference, limit=200_000):
    """Sample tumor and non-air background values; air is split off with Otsu on Post1."""
    rng = np.random.default_rng(42)
    threshold = threshold_otsu(reference.ravel()[::17].astype(np.float32))
    groups = (volume[tumor], volume[(reference > threshold) & ~tumor])
    return [rng.choice(group, limit, replace=False) if len(group) > limit else group
            for group in groups]


def figure1_input_physics(cases, path):
    """cases: dicts with id, label, image (2,D,H,W) and mask (D,H,W)."""
    figure, axes = plt.subplots(len(cases), 6, figsize=(19, 3.6 * len(cases)), squeeze=False,
                                gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.1, 1.1]})
    for row, case in zip(axes, cases):
        post1 = np.asarray(case["image"][0], dtype=np.float32)
        subtraction = np.asarray(case["image"][1], dtype=np.float32)
        pre, mask = post1 - subtraction, np.asarray(case["mask"], dtype=bool)
        z = best_slice(mask)
        limit = float(max(np.percentile(np.abs(subtraction[z]), 99.5), 1e-6))
        shared = _window(post1, mask)
        zoom = square_crop(mask[z], margin=8, minimum=32)
        # Put the inset in the corner opposite to the tumor so it never hides it.
        rows, columns_ = np.nonzero(mask[z])
        left = len(columns_) and columns_.mean() > mask.shape[2] / 2
        bottom = len(rows) and rows.mean() > mask.shape[1] / 2
        corner = [0.01 if left else 0.64, 0.01 if bottom else 0.64, 0.35, 0.35]
        columns = (
            (pre[z], "Z(Pre)", shared),
            (post1[z], "Z(Post1) · IP1", shared),
            (subtraction[z], "Z(Post1) − Z(Pre) · IP2", {"cmap": "RdBu_r", "vmin": -limit, "vmax": limit}),
            (post1[z], "Expert contour", shared),
        )
        for index, (axis, (plane, title, options)) in enumerate(zip(row, columns)):
            _show(axis, plane, title, **options)
            inset = axis.inset_axes(corner)
            _show(inset, plane[zoom], **options)
            for spine in inset.spines.values():
                spine.set_edgecolor("cyan")
            if index == 3:
                _contour(axis, mask[z], "lime")
                _contour(inset, mask[z][zoom], "lime")
        row[0].set_ylabel(f"{case['label']}\n{case['id']}", fontsize=9)
        for axis, volume, name in ((row[4], post1, "IP1 intensity"), (row[5], subtraction, "IP2 intensity")):
            tumor, background = tissue_and_tumor(volume, mask, post1)
            values = np.concatenate([tumor, background])
            if not len(values):
                continue
            bins = np.linspace(*np.percentile(values, [0.5, 99.5]), 60)
            for group, label, color in ((tumor, "Tumor", "#d62728"), (background, "Tissue", "#7f7f7f")):
                if len(group):
                    axis.hist(group, bins=bins, density=True, histtype="stepfilled",
                              alpha=0.45, color=color, label=label)
            axis.set_title(name, fontsize=9)
            axis.set_xlabel("z-score", fontsize=8)
            axis.set_yticks([])
            axis.legend(fontsize=8, frameon=False)
    figure.suptitle("Figure 1 · Why IP3: anatomy (Post1) and enhancement kinetics (signed subtraction)")
    figure.tight_layout()
    return _save(figure, path)


# Figure 2 -------------------------------------------------------------------

PIPELINE_STAGES = (
    ("Multi-phase DCE-MRI", "Pre, Post1 … Post-N\nexpert mask (labels and scoring only)", "#eef2f7"),
    ("Preprocessing", "RAS orientation\n1 mm isotropic grid\nshared z-score over all phases", "#e4f1ee"),
    ("IP3 input", "C1 = Z(Post1)\nC2 = Z(Post1) − Z(Pre), signed\nfull field of view, no crop", "#eef2f7"),
    ("Training (13 runs, locked)", "3D patches 96³, AdamW, Dice+BCE\nM1 nnU-Net · M2 Attention U-Net\nM3 Swin UNETR", "#f2ecf8"),
    ("Sliding-window inference", "Gaussian blending, overlap 0.5\nsigmoid → probability map\nsingle model, no ensembling", "#f2ecf8"),
    ("3D post-processing (CPU)", "PP0 raw · PP1 hysteresis\nPP2 LCC + fill holes\nPP3 multifocal-aware\nlocked on 177 validation cases", "#fbf1e3"),
    ("Evaluation and statistics", "Dice, HD95, FP/case, lesion recall\nstratified bootstrap, Wilcoxon\nsubgroups · test scored once", "#fbf1e3"),
)


def figure2_pipeline_overview(path):
    figure, axis = plt.subplots(figsize=(16, 8))
    axis.set(xlim=(0, 16), ylim=(0, 8))
    axis.axis("off")
    # Four boxes left to right, then three back right to left.
    positions = [(0.2, 4.7), (4.2, 4.7), (8.2, 4.7), (12.2, 4.7), (12.2, 1.0), (8.2, 1.0), (4.2, 1.0)]
    for (x, y), (title, body, color) in zip(positions, PIPELINE_STAGES):
        axis.add_patch(FancyBboxPatch((x, y), 3.4, 2.4, boxstyle="round,pad=0.05,rounding_size=0.2",
                                      facecolor=color, edgecolor="#5b6b73"))
        axis.text(x + 1.7, y + 2.05, title, ha="center", va="center", fontsize=11, fontweight="bold")
        axis.text(x + 1.7, y + 0.9, body, ha="center", va="center", fontsize=9, linespacing=1.6)
    for (x0, y0), (x1, y1) in zip(positions, positions[1:]):
        if y0 != y1:
            start, end = (x0 + 1.7, y0 - 0.1), (x1 + 1.7, y1 + 2.5)
        elif x1 > x0:
            start, end = (x0 + 3.5, y0 + 1.2), (x1 - 0.1, y1 + 1.2)
        else:
            start, end = (x0 - 0.1, y0 + 1.2), (x1 + 3.5, y1 + 1.2)
        axis.annotate("", xy=end, xytext=start,
                      arrowprops={"arrowstyle": "-|>", "color": "#5b6b73", "linewidth": 1.8})
    axis.set_title("Figure 2 · SCB-TumorSeg end-to-end pipeline", fontsize=13)
    return _save(figure, path)


# Figure 3 -------------------------------------------------------------------

RUN_COLORS = {"M1_IP1": "C7", "M1_IP2": "C1", "M1_IP3": "C0", "M2_IP3": "C3", "M3_IP3": "C2"}


def _curves(axis, histories, summaries, names, title, star):
    loss_axis = axis.twinx()
    for index, name in enumerate(names):
        history, color = histories[name], RUN_COLORS.get(name, f"C{index}")
        scored = history.dropna(subset=["val_dice"])
        axis.plot(scored.epoch, scored.val_dice, color=color, label=name, linewidth=1.6)
        loss_axis.plot(history.epoch, history.train_loss, color=color, linestyle=":", linewidth=1.0)
        if star:
            axis.plot(summaries[name]["best_epoch"], summaries[name]["best_val_dice"], "*",
                      color=color, markersize=13, markeredgecolor="black")
    axis.set(title=title, xlabel="Epoch", ylabel="Validation Dice (solid)", ylim=(0, 0.8))
    loss_axis.set_ylabel("Training loss (dotted)")
    axis.legend(fontsize=8, loc="center right")


def figure3_learning_curves(histories, summaries, inputs, backbones, variants, control, context, path):
    """variants maps a label to a run name; control and context are M1_IP3 and D0 run names."""
    figure, axes = plt.subplots(1, 3, figsize=(20, 5.5))
    _curves(axes[0], histories, summaries, inputs, "A · Input configurations on M1", star=False)
    _curves(axes[1], histories, summaries, backbones, "B · Backbones on IP3 (★ best epoch)", star=True)
    scores = np.array([summaries[run]["best_val_dice"] for run in variants.values()])
    order = np.argsort(scores)
    labels = [list(variants)[i] for i in order]
    y = np.arange(len(order))
    for offset, run, label, color in ((0.2, control, "vs M1_IP3", "#4c72b0"), (-0.2, context, "vs D0", "#dd8452")):
        delta = 100 * (scores[order] - summaries[run]["best_val_dice"])
        bars = axes[2].barh(y + offset, delta, height=0.38, color=color, label=label)
        axes[2].bar_label(bars, fmt="%+.2f", fontsize=7, padding=2)
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].margins(x=0.18)
    axes[2].set_yticks(y, labels)
    axes[2].set(title="C · Variants: Δ best validation Dice", xlabel="Δ Dice (percentage points)")
    axes[2].legend(fontsize=8, loc="best")
    figure.tight_layout()
    return _save(figure, path)


# Figure 4 -------------------------------------------------------------------

def figure4_error_maps(cases, path):
    """cases: dicts with id, label, image, mask and predictions {name: (mask, dice, hd95)}."""
    names = list(cases[0]["predictions"])
    columns = 3 + len(names)
    figure, axes = plt.subplots(len(cases), columns, figsize=(3.1 * columns, 3.3 * len(cases)),
                                squeeze=False)
    for row, case in zip(axes, cases):
        post1, subtraction = case["image"][0], case["image"][1]
        mask = np.asarray(case["mask"], dtype=bool)
        z = best_slice(mask)
        union = mask[z].copy()
        for prediction, _, _ in case["predictions"].values():
            union |= np.asarray(prediction[z], dtype=bool)
        crop = square_crop(union)
        shared = _window(post1, mask)
        limit = float(max(np.percentile(np.abs(subtraction[z][crop]), 99.5), 1e-6))
        _show(row[0], post1[z][crop], "Post1", **shared)
        _show(row[1], subtraction[z][crop], "Post1 − Pre", cmap="RdBu_r", vmin=-limit, vmax=limit)
        _show(row[2], post1[z][crop], "Expert", **shared)
        _contour(row[2], mask[z][crop], "lime", 1.3)
        row[0].set_ylabel(f"{case['label']}\n{case['id']}", fontsize=9)
        for axis, name in zip(row[3:], names):
            prediction, dice, hd95 = case["predictions"][name]
            _show(axis, post1[z][crop], f"{name}\nDice {dice:.3f} · HD95 {hd95:.1f} mm", **shared)
            axis.imshow(error_overlay(prediction[z][crop], mask[z][crop]), origin="lower",
                        interpolation="nearest")
    handles = [Patch(color=color, label=label) for color, label in
               ((TP_COLOR, "True positive"), (FP_COLOR, "False positive"), (FN_COLOR, "False negative"))]
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    figure.suptitle("Figure 4 · Test error maps (axial slice with largest expert area; metrics are 3D)")
    figure.tight_layout(rect=(0, 0.03, 1, 0.98), h_pad=2.5)
    return _save(figure, path)


# Figure 5 -------------------------------------------------------------------

def _circle_false_positives(axis, prediction, truth):
    labels, _ = ndimage.label(prediction, CONNECTIVITY)
    axis.set_autoscale_on(False)  # circles near the border must not pad the image
    for component, box in enumerate(ndimage.find_objects(labels), 1):
        if not ((labels[box] == component) & truth[box]).any():
            rows, columns = box[1], box[2]
            radius = max(rows.stop - rows.start, columns.stop - columns.start) / 2 + 7
            center = (columns.start + columns.stop - 1) / 2, (rows.start + rows.stop - 1) / 2
            axis.add_patch(Circle(center, radius, fill=False, edgecolor="cyan", linewidth=1.3))


def figure5_postprocessing(cases, path):
    """cases: dicts with id, label, post1, mask, probability and masks {name: mask}.

    The first mask must be the raw PP0 prediction. Every case needs the same mask names.
    """
    names = list(cases[0]["masks"])
    columns = 1 + len(names)
    figure = plt.figure(figsize=(3.7 * columns, 7.0 * len(cases)))
    grid = figure.add_gridspec(2 * len(cases), columns)
    for number, case in enumerate(cases):
        mask = np.asarray(case["mask"], dtype=bool)
        background = np.asarray(case["post1"], dtype=np.float32).max(axis=0)
        low, high = np.percentile(background, [1, 99.5])
        shared = {"vmin": float(low), "vmax": float(max(high, low + 1e-6))}
        truth = mask.any(axis=0)

        axis = figure.add_subplot(grid[2 * number, 0])
        _show(axis, background, "Probability (max projection)", **shared)
        probability = np.asarray(case["probability"]).max(axis=0)
        heat = axis.imshow(np.ma.masked_less(probability, 0.05), cmap="inferno", vmin=0, vmax=1,
                           origin="lower", alpha=0.85)
        figure.colorbar(heat, ax=axis, fraction=0.046, pad=0.02)
        _contour(axis, truth, "lime")
        axis.set_ylabel(f"{case['label']}\n{case['id']}", fontsize=10)

        box = union_box([mask, *case["masks"].values()])
        for column, name in enumerate(names, 1):
            prediction = np.asarray(case["masks"][name], dtype=bool)
            axis = figure.add_subplot(grid[2 * number, column])
            _show(axis, background, name, **shared)
            _contour(axis, truth, "lime")
            _contour(axis, prediction.any(axis=0), "red")
            if column == 1:
                _circle_false_positives(axis, prediction, mask)
            axis3d = figure.add_subplot(grid[2 * number + 1, column], projection="3d")
            draw_surfaces(axis3d, mask, prediction, box)
    figure.legend(handles=surface_legend() + [Patch(fill=False, edgecolor="cyan", label="False-positive cluster (PP0)")],
                  loc="lower center", ncol=3, frameon=False)
    figure.suptitle("Figure 5 · From probability map to post-processed mask (green: expert, red: prediction)")
    figure.tight_layout(rect=(0, 0.02, 1, 0.98))
    return _save(figure, path)


# Figure 6 -------------------------------------------------------------------

FAIRNESS_PANELS = (
    ("Cohort", ("dataset",)),
    ("Tumor size and focality", ("size_group", "focality")),
    ("MRI field of view", ("mri_view",)),
    ("Subtype and age", ("tumor_subtype", "age_group")),
)
GROUP_ORDER = ("small", "other", "unifocal", "multifocal", "<40", "40-49", "50-59", ">=60")
SHORT_NAMES = {"small": "≤ Q25", "other": "> Q25", "Triple Negative": "TNBC", "HER2-enriched": "HER2-enr", "multifocal": "multi",
               "unifocal": "uni", "bilateral": "bilat.", "unilateral": "unilat."}


def figure6_subgroup_fairness(raw, processed, path):
    """raw and processed: metrics frames of one model with the metadata columns attached."""
    figure, axes = plt.subplots(2, 4, figsize=(24, 9.5),
                                gridspec_kw={"width_ratios": [1, 1.1, 0.7, 1.9]})
    distances = np.concatenate([frame.hd95_mm.to_numpy(float) for frame in (raw, processed)])
    finite = distances[np.isfinite(distances)]
    hd95_top = max(12.0, 1.4 * finite.max()) if len(finite) else 12.0
    for column, (title, keys) in enumerate(FAIRNESS_PANELS):
        groups = [(key, value) for key in keys for value in sorted(
            raw[key].unique(), key=lambda v: (GROUP_ORDER.index(v) if v in GROUP_ORDER else 0, v))
            if value != "unknown"]
        labels = [f"{SHORT_NAMES.get(value, value)}\nn={(raw[key] == value).sum()}" for key, value in groups]
        for row, metric, name in ((0, "dice", "Dice"), (1, "hd95_mm", "HD95 (mm, finite)")):
            axis = axes[row, column]
            for offset, frame, color in ((-0.19, raw, "#b0b0b0"), (0.19, processed, "#4c72b0")):
                values = [frame.loc[frame[key] == value, metric].to_numpy(float) for key, value in groups]
                values = [group[np.isfinite(group)] for group in values]
                filled = [i for i, group in enumerate(values) if len(group)]
                if filled:
                    axis.boxplot([values[i] for i in filled], positions=[i + offset for i in filled],
                                 widths=0.34, patch_artist=True, manage_ticks=False,
                                 boxprops={"facecolor": color}, medianprops={"color": "black"},
                                 flierprops={"markersize": 2})
            axis.set_xticks(range(len(groups)), labels, fontsize=8, rotation=45 if column == 3 else 0)
            axis.set_xlim(-0.6, len(groups) - 0.4)
            if column == 0:
                axis.set_ylabel(name)
            if row == 0:
                axis.set(title=title, ylim=(-0.02, 1.02))
            else:
                axis.set_yscale("symlog", linthresh=10)
                axis.set_ylim(0, hd95_top)
                axis.set_yticks([tick for tick in (0, 5, 10, 20, 50, 100, 200, 400) if tick <= hd95_top])
                axis.yaxis.set_major_formatter(ScalarFormatter())
    infinite = [int(np.isinf(frame.hd95_mm).sum()) for frame in (raw, processed)]
    figure.legend(handles=[Patch(color="#b0b0b0", label=f"Raw (HD95 = inf: {infinite[0]})"),
                           Patch(color="#4c72b0", label=f"+ PP_selected (HD95 = inf: {infinite[1]})")],
                  loc="lower center", ncol=2, frameon=False)
    figure.suptitle("Figure 6 · Subgroup robustness before and after post-processing")
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    return _save(figure, path)
