"""Safe acquisition-time parsing and training-only normalization."""

import ast
import hashlib
import math
import statistics


def parse_timing(value):
    """Return (Pre to Post1 seconds, reason); invalid values are missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None, "missing"
    try:
        values = ast.literal_eval(value) if isinstance(value, str) else value
        if not isinstance(values, (tuple, list)) or len(values) < 2:
            return None, "not_two_phases"
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in values[:2]):
            return None, "non_numeric"
        pre, post = map(float, values[:2])
        if not math.isfinite(pre) or not math.isfinite(post) or pre < 0 or post - pre <= 0:
            return None, "invalid_interval"
        return post - pre, "observed"
    except (ValueError, SyntaxError, TypeError, OverflowError):
        return None, "malformed"


def fit_timing_stats(records, sidecar_sha256, epsilon=1e-6):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    train = [r for r in records if r["split"] == "train"]
    ids = [str(r["patient_id"]) for r in train]
    if len(ids) != len(set(x.casefold() for x in ids)):
        raise ValueError("Duplicate train IDs")
    observed = [float(r["pre_post1_seconds"]) for r in train if not r["timing_missing"]]
    if not observed or any(not math.isfinite(x) or x <= 0 for x in observed):
        raise ValueError("Train split has no valid observed timing or invalid values")
    return {"schema": "timing_v1", "feature_order": ["timing_z", "timing_missing"],
            "unit": "seconds", "mean": statistics.mean(observed),
            "std": max(statistics.pstdev(observed), epsilon), "epsilon": epsilon,
            "train_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
            "sidecar_sha256": sidecar_sha256}


def normalize_timing(seconds, stats):
    if stats.get("schema") != "timing_v1" or stats.get("feature_order") != ["timing_z", "timing_missing"]:
        raise ValueError("Invalid metadata schema")
    std, mean = float(stats["std"]), float(stats["mean"])
    if stats.get("unit") != "seconds" or not math.isfinite(std) or std <= 0 or not math.isfinite(mean):
        raise ValueError("Invalid training statistics")
    if seconds is None:
        return [0.0, 1.0]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Timing must be positive finite seconds")
    return [(float(seconds) - mean) / std, 0.0]
