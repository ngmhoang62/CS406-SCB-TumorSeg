"""Paired patient-level Dice comparison with a cohort-stratified bootstrap per seed."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def comparison(control, candidate):
    if control.name.removesuffix("_postprocessed") != candidate.name.removesuffix("_postprocessed"):
        raise ValueError("Pair the same evaluation split")
    a, b = [read_json(p / "evaluation_config.json") for p in (control, candidate)]
    for key in ("threshold", "patch_size", "overlap", "data_signature", "ip"):
        if a[key] != b[key]:
            raise ValueError(f"Cannot pair runs with different {key}")
    runs = [read_json(p.parent / "resolved_experiment.json") for p in (control, candidate)]
    seed = runs[0]["provenance"]["seed"]
    if runs[1]["provenance"]["seed"] != seed:
        raise ValueError("Pair matching training seeds")
    if b.get("variant") == "global-context" and (
            a.get("variant", "baseline") != "baseline" or
            runs[0]["run_config"]["config"]["training"].get("spatial_transform_mode") != "case_before_crop"):
        raise ValueError("Use D0 as control for global context")
    keys = ["patient_id", "dataset"]
    columns = keys + ["dice", "hd95_mm"]
    a, b = (pd.read_csv(path / "metrics.csv")[columns] for path in (control, candidate))
    for frame in (a, b):
        if (frame.patient_id.duplicated().any() or frame[keys].isna().any().any()
                or not np.isfinite(frame.dice).all() or not frame.dice.between(0, 1).all()):
            raise ValueError("Missing or duplicate patient or invalid Dice")
    frame = a.merge(b, on=keys, how="outer", validate="one_to_one", indicator=True,
                    suffixes=("_control", "_candidate"), sort=True)
    if frame.empty or (frame.pop("_merge") != "both").any():
        raise ValueError("Runs must cover the same patients and cohorts")
    frame["delta_dice"] = frame.dice_candidate - frame.dice_control
    frame["seed"] = seed
    draws = np.zeros(2000)
    rng = np.random.default_rng(42)
    for _, group in frame.groupby("dataset"):
        values = group.delta_dice.to_numpy()
        draws += rng.choice(values, size=(2000, len(values)), replace=True).sum(1)
    ci = np.quantile(draws / len(frame), [.025, .975])
    summary = {"seed": seed, "n": len(frame), "mean_delta_dice": frame.delta_dice.mean(),
               "ci_low": ci[0], "ci_high": ci[1]}
    for role in ("control", "candidate"):
        hd = frame[f"hd95_mm_{role}"]
        summary[f"dice_{role}"] = frame[f"dice_{role}"].mean()
        summary[f"hd95_mm_{role}"] = hd.to_numpy().mean()
        summary[f"inf_{role}"] = int(np.isinf(hd).sum())
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", type=Path, required=True,
                        metavar=("CONTROL_SPLIT_DIR", "CANDIDATE_SPLIT_DIR"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, summaries = [], []
    for control, candidate in args.pair:
        frame, summary = comparison(control, candidate)
        if any(s["seed"] == summary["seed"] for s in summaries):
            raise ValueError("Duplicate seed in paired comparison")
        if rows and not frame[["patient_id", "dataset"]].equals(rows[0][["patient_id", "dataset"]]):
            raise ValueError("Cohorts changed across seeds")
        rows.append(frame)
        summaries.append(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(args.output / "comparison.csv", index=False)
    frame = pd.DataFrame(summaries)
    frame.to_csv(args.output / "comparison_by_seed.csv", index=False)
    frame[["dice_control", "dice_candidate", "mean_delta_dice"]].agg(["mean", "std"]).to_csv(
        args.output / "comparison_across_seeds.csv")


if __name__ == "__main__":
    main()
