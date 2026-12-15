"""Paired patient-level statistics and subgroup tables for Phase 4 (CPU only)."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# breast_density is deliberately absent: 96% of the public records lack it.
AXES = ("dataset", "size_group", "focality", "mri_view", "field_strength",
        "manufacturer", "tumor_subtype", "age_group")
METRIC_COLUMNS = ("patient_id", "dataset", "dice", "hd95_mm", "size_group", "gt_empty",
                  "pred_empty", "fp_components", "gt_components", "detected_components")


def load_metrics(split_dir):
    """Read one evaluation metrics.csv and reject rows that would corrupt statistics."""
    path = Path(split_dir) / "metrics.csv"
    frame = pd.read_csv(path, dtype={"patient_id": str})
    missing = set(METRIC_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if frame.empty or frame.patient_id.isna().any() or frame.patient_id.duplicated().any():
        raise ValueError(f"{path}: patient_id must be present and unique")
    if not frame.dice.between(0, 1).all() or frame.hd95_mm.isna().any() or (frame.hd95_mm < 0).any():
        raise ValueError(f"{path}: Dice must be in [0, 1] and HD95 non-negative or inf")
    return frame.sort_values("patient_id").reset_index(drop=True)


def _join_key(ids):
    return ids.astype(str).str.strip().str.casefold()


def load_metadata(clinical_excel, splits_csv):
    """One row per split patient with the subgroup columns used in the report."""
    clinical = pd.read_excel(clinical_excel, sheet_name="dataset_info")
    splits = pd.read_csv(splits_csv, dtype={"patient_id": str})
    for label, frame in (("clinical", clinical), ("split", splits)):
        frame["_key"] = _join_key(frame.patient_id)
        if frame.patient_id.isna().any() or frame._key.duplicated().any():
            raise ValueError(f"{label} table has missing or duplicate patient IDs")
    columns = ["_key", "age", "multifocal_cancer", "bilateral_mri", "field_strength", "manufacturer"]
    merged = splits[["_key", "patient_id", "tumor_subtype"]].merge(
        clinical[columns], on="_key", how="left", validate="one_to_one", indicator=True)
    if (merged.pop("_merge") != "both").any():
        raise ValueError("Some split patients have no clinical record")
    age = pd.cut(merged.pop("age"), [-np.inf, 40, 50, 60, np.inf], right=False,
                 labels=["<40", "40-49", "50-59", ">=60"])
    merged["age_group"] = age.astype(object).fillna("unknown")
    merged["focality"] = merged.pop("multifocal_cancer").map(
        {0: "unifocal", 1: "multifocal"}).fillna("unknown")
    merged["mri_view"] = merged.pop("bilateral_mri").map(
        {0: "unilateral", 1: "bilateral"}).fillna("unknown")
    merged["field_strength"] = merged.field_strength.map(
        lambda v: f"{v:g}T" if pd.notna(v) else "unknown")
    for name in ("manufacturer", "tumor_subtype"):
        merged[name] = merged[name].fillna("unknown")
    return merged.drop(columns="_key")


def attach_metadata(metrics, metadata):
    """Left join that keeps exactly the evaluated patients, in the same order."""
    lookup = metadata.assign(_key=_join_key(metadata.patient_id)).drop(columns="patient_id")
    merged = metrics.assign(_key=_join_key(metrics.patient_id)).merge(
        lookup, on="_key", how="left", validate="one_to_one", indicator=True)
    unmatched = merged.loc[merged.pop("_merge") != "both", "patient_id"]
    if len(unmatched):
        raise ValueError(f"No metadata for patients: {list(unmatched)[:5]}")
    return merged.drop(columns="_key")


def _quartiles(values):
    return np.percentile(values, [25, 50, 75]) if len(values) else [np.nan] * 3


def summarize(frame):
    """Report finite HD95 separately so that one empty prediction cannot make the mean inf."""
    dice = frame.dice.to_numpy(dtype=float)
    hd = frame.hd95_mm.to_numpy(dtype=float)
    finite = hd[np.isfinite(hd)]
    positive = frame.loc[~frame.gt_empty.astype(bool)]
    total = frame.gt_components.sum()
    dice_q1, dice_median, dice_q3 = _quartiles(dice)
    hd_q1, hd_median, hd_q3 = _quartiles(finite)
    return {
        "cases": len(frame),
        "dice_mean": dice.mean(), "dice_sd": dice.std(ddof=1) if len(dice) > 1 else np.nan,
        "dice_median": dice_median, "dice_q1": dice_q1, "dice_q3": dice_q3,
        "hd95_finite_cases": len(finite), "hd95_inf_cases": int(np.isinf(hd).sum()),
        "hd95_finite_mean": finite.mean() if len(finite) else np.nan,
        "hd95_finite_median": hd_median, "hd95_finite_q1": hd_q1, "hd95_finite_q3": hd_q3,
        "hd95_finite_p95": np.percentile(finite, 95) if len(finite) else np.nan,
        "empty_prediction_rate": positive.pred_empty.astype(bool).mean() if len(positive) else np.nan,
        "fp_components_per_case": frame.fp_components.mean(),
        "lesion_recall": frame.detected_components.sum() / total if total else np.nan,
    }


def pair_cases(control, candidate):
    merged = control.merge(candidate, on=["patient_id", "dataset"], how="outer", sort=True,
                           validate="one_to_one", indicator=True,
                           suffixes=("_control", "_candidate"))
    if (merged.pop("_merge") != "both").any():
        raise ValueError("Paired runs must cover the same patients and cohorts")
    return merged


def bootstrap_ci(pairs, draws=2000, seed=42):
    """Cohort-stratified paired bootstrap, identical to scripts/compare_experiments.py."""
    totals = np.zeros(draws)
    rng = np.random.default_rng(seed)
    delta = pairs.dice_candidate - pairs.dice_control
    for _, group in delta.groupby(pairs.dataset):
        values = group.to_numpy()
        totals += rng.choice(values, size=(draws, len(values)), replace=True).sum(1)
    return np.quantile(totals / len(pairs), [.025, .975])


def wilcoxon_p(control, candidate):
    """Two-sided signed-rank p-value over pairs where both values are finite."""
    control, candidate = np.asarray(control, float), np.asarray(candidate, float)
    finite = np.isfinite(control) & np.isfinite(candidate)
    difference = candidate[finite] - control[finite]
    if not len(difference):
        return np.nan, 0
    if not difference.any():
        return 1.0, len(difference)
    return float(wilcoxon(difference).pvalue), len(difference)


def paired_test(control, candidate):
    """Deltas are candidate minus control; a negative HD95 delta is an improvement."""
    pairs = pair_cases(control, candidate)
    low, high = bootstrap_ci(pairs)
    hd_control = pairs.hd95_mm_control.to_numpy(dtype=float)
    hd_candidate = pairs.hd95_mm_candidate.to_numpy(dtype=float)
    finite = np.isfinite(hd_control) & np.isfinite(hd_candidate)
    hd_delta = hd_candidate[finite] - hd_control[finite]
    p_hd, n_hd = wilcoxon_p(hd_control, hd_candidate)
    return {
        "n": len(pairs),
        "mean_delta_dice": float((pairs.dice_candidate - pairs.dice_control).mean()),
        "ci_low": float(low), "ci_high": float(high),
        "wilcoxon_p_dice": wilcoxon_p(pairs.dice_control, pairs.dice_candidate)[0],
        "hd95_finite_pairs": n_hd,
        "mean_delta_hd95_mm": hd_delta.mean() if n_hd else np.nan,
        "median_delta_hd95_mm": np.median(hd_delta) if n_hd else np.nan,
        "wilcoxon_p_hd95": p_hd,
        "hd95_inf_control": int(np.isinf(hd_control).sum()),
        "hd95_inf_candidate": int(np.isinf(hd_candidate).sum()),
    }


def main_table(runs):
    """runs maps (model, "Raw" | "PP") to a metrics frame with metadata."""
    return pd.DataFrame([{"model": model, "postprocessing": variant, **summarize(frame)}
                         for (model, variant), frame in runs.items()])


def subgroup_table(runs):
    rows = []
    for (model, variant), frame in runs.items():
        raw = runs.get((model, "Raw"))
        for axis in AXES:
            for group, part in frame.groupby(axis, sort=True):
                row = {"model": model, "postprocessing": variant, "axis": axis, "group": group,
                       **summarize(part)}
                if variant == "PP" and raw is not None:
                    test = paired_test(raw.loc[raw.patient_id.isin(part.patient_id)], part)
                    row.update({f"vs_raw_{key}": test[key] for key in
                                ("mean_delta_dice", "ci_low", "ci_high", "wilcoxon_p_dice",
                                 "mean_delta_hd95_mm", "wilcoxon_p_hd95")})
                rows.append(row)
    return pd.DataFrame(rows)


def paired_table(runs):
    """Raw versus post-processed per model, then every backbone pair on equal footing."""
    models = list(dict.fromkeys(model for model, _ in runs))
    comparisons = [((model, "Raw"), (model, "PP")) for model in models]
    comparisons += [((first, variant), (second, variant))
                    for i, first in enumerate(models) for second in models[i + 1:]
                    for variant in ("Raw", "PP")]
    rows = [{"control": f"{a[0]} {a[1]}", "candidate": f"{b[0]} {b[1]}",
             **paired_test(runs[a], runs[b])}
            for a, b in comparisons if a in runs and b in runs]
    return pd.DataFrame(rows)


def markdown_table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def _number(value, digits=4):
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def _p_value(value):
    if pd.isna(value):
        return "n/a"
    return f"{value:.2e}" if value < 1e-3 else f"{value:.4f}"


def summary_markdown(table, leading):
    """Render summarize() columns; `leading` names the identifier columns."""
    header = [*leading, "n", "Dice mean ± SD", "Dice median [IQR]", "HD95 mean (mm)",
              "HD95 median [IQR]", "HD95 p95", "HD95 = inf", "Empty pred.", "FP/case",
              "Lesion recall"]
    rows = []
    for row in table.to_dict("records"):
        rows.append([
            *[row[name] for name in leading], row["cases"],
            f"{_number(row['dice_mean'])} ± {_number(row['dice_sd'])}",
            f"{_number(row['dice_median'])} [{_number(row['dice_q1'])}, {_number(row['dice_q3'])}]",
            _number(row["hd95_finite_mean"], 2),
            f"{_number(row['hd95_finite_median'], 2)} "
            f"[{_number(row['hd95_finite_q1'], 2)}, {_number(row['hd95_finite_q3'], 2)}]",
            _number(row["hd95_finite_p95"], 2), row["hd95_inf_cases"],
            _number(row["empty_prediction_rate"]), _number(row["fp_components_per_case"], 2),
            _number(row["lesion_recall"]),
        ])
    return markdown_table(header, rows)


def paired_markdown(table):
    header = ["Control", "Candidate", "n", "ΔDice [95% CI]", "p (Dice)",
              "ΔHD95 mean (mm)", "p (HD95)", "HD95 pairs", "inf (control/candidate)"]
    rows = [[row["control"], row["candidate"], row["n"],
             f"{row['mean_delta_dice']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]",
             _p_value(row["wilcoxon_p_dice"]), _number(row["mean_delta_hd95_mm"], 2),
             _p_value(row["wilcoxon_p_hd95"]), row["hd95_finite_pairs"],
             f"{row['hd95_inf_control']}/{row['hd95_inf_candidate']}"]
            for row in table.to_dict("records")]
    return markdown_table(header, rows)
