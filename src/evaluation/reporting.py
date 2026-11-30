"""Full-volume lesion, size and resource diagnostics."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage


def peak_ram():
    if sys.platform == "win32":
        import psutil
        return int(psutil.Process().memory_info().peak_wset)
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * (1 if sys.platform == "darwin" else 1024))


def train_volume_quartile(paths):
    frame = pd.read_csv(paths["splits_metadata_csv"])
    volumes = []
    for patient in frame.loc[frame.split == "train", "patient_id"]:
        with np.load(Path(paths["processed_npz_dir"]) / f"{patient}.npz", allow_pickle=False) as case:
            volumes.append(float(np.count_nonzero(case["mask"]) * np.prod(case["spacing"])))
    if not volumes:
        raise ValueError("A training split is required for the size threshold")
    return float(np.quantile(volumes, 0.25))


def case_diagnostics(pred, truth, spacing, quartile):
    p, t = np.asarray(pred, dtype=bool), np.asarray(truth, dtype=bool)
    connectivity = np.ones((3, 3, 3), dtype=bool)
    pl, npred = ndimage.label(p, connectivity)
    tl, ngt = ndimage.label(t, connectivity)
    overlap = p & t
    matched_gt = len(np.unique(tl[overlap]))
    volume = float(t.sum() * np.prod(spacing))
    return {"gt_volume_mm3": volume, "size_group": "small" if volume <= quartile else "other",
            "gt_empty": not t.any(), "pred_empty": not p.any(),
            "fp_components": npred - len(np.unique(pl[overlap])),
            "gt_components": ngt, "detected_components": matched_gt,
            "lesion_recall": matched_gt/ngt if ngt else np.nan}


def grouped_metrics(frame, key):
    records = []
    for name, part in frame.groupby(key, sort=True):
        positive = part.loc[~part.gt_empty]
        total = int(part.gt_components.sum())
        hd = part.hd95_mm.to_numpy()
        finite = hd[np.isfinite(hd)]
        records.append({key: name, "cases": len(part), "dice": part.dice.mean(),
                        "hd95_mm": hd.mean(), "hd95_inf_cases": int(np.isinf(hd).sum()),
                        "hd95_finite_cases": len(finite),
                        "hd95_finite_p95": np.percentile(finite, 95) if len(finite) else np.nan,
                        "empty_prediction_rate_on_positive": positive.pred_empty.mean(),
                        "fp_components_per_case": part.fp_components.mean(),
                        "lesion_recall": part.detected_components.sum()/total if total else np.nan})
    return pd.DataFrame(records)


def permute_observed(frame, vectors, seed):
    shuffled = dict(vectors)
    rng = np.random.default_rng(seed)
    for _, part in frame.groupby("dataset", sort=True):
        ids = sorted(i for i in part.patient_id if vectors[i][1] == 0)
        for dst, src in zip(ids, rng.permutation(ids)):
            shuffled[dst] = vectors[src]
    return shuffled
