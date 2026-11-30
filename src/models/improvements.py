"""Resolve one experimental branch into a JSON/checkpoint-safe configuration."""

import math

VARIANTS = ("baseline", "dual-add", "dual-gated", "boundary", "cse",
            "global-context", "meta-concat", "meta-film")


def resolve_improvement_spec(variant, cfg):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model variant {variant!r}")
    model = cfg.get("model", cfg)
    stages = len(model.get("nnunet_features", [32, 64, 128, 256, 320, 320]))
    groups = cfg.get("improvements", {})
    group, defaults = {
        "boundary": ("boundary", {"weight": 0.2, "radius": 1}),
        "cse": ("cse", {"decoder_stage": 2, "reduction": 16}),
        "global-context": ("global_context", {"decoder_stage": 2, "max_input_dim": 128,
                          "features": [16, 32, 64], "fusion": "concat_projection", "align_corners": False}),
    }.get(variant, (None, {}))
    if variant.startswith("meta-"):
        group, defaults = "metadata", {"encoder_stage": 2, "hidden_dim": 64, "feature_set": "timing",
                                      "missing_policy": "standardized_zero_with_flag", "dropout_probability": 0.0}
    options = groups.get(group, {})
    if options.keys() - defaults.keys():
        raise ValueError(f"Unknown {group} settings: {options.keys() - defaults.keys()}")
    spec = {"variant": variant, **defaults, **options}
    for name in ("radius", "reduction", "hidden_dim", "max_input_dim"):
        if name in spec and (type(spec[name]) is not int or spec[name] < 1):
            raise ValueError(f"{name} must be a positive integer")
    for name, bound in (("decoder_stage", stages-1), ("encoder_stage", stages)):
        if name in spec and (type(spec[name]) is not int or not 0 <= spec[name] < bound):
            raise ValueError(f"{name} outside the configured network")
    if variant == "boundary" and (not math.isfinite(spec["weight"]) or spec["weight"] < 0):
        raise ValueError("Invalid boundary weight")
    if variant == "global-context":
        if (spec["fusion"] != "concat_projection" or spec["align_corners"] is not False
                or spec["max_input_dim"] < 4 or len(spec["features"]) != 3
                or any(type(f) is not int or f < 2 for f in spec["features"])):
            raise ValueError("Invalid context configuration")
    if variant.startswith("meta-"):
        if (spec["feature_set"] != "timing" or spec["missing_policy"] != "standardized_zero_with_flag"
                or not 0 <= spec["dropout_probability"] <= 1):
            raise ValueError("Invalid timing configuration")
    return spec


def checkpoint_spec(run):
    variant = run.get("variant", "baseline")
    if "improvement_spec" in run:
        if run.get("spec_version") != 1 or run["improvement_spec"]["variant"] != variant:
            raise ValueError("Checkpoint improvement spec/version mismatch")
        return run["improvement_spec"]
    if variant not in ("baseline", "boundary", "dual-add", "dual-gated"):
        raise ValueError("Missing improvement spec for a new variant")
    cfg = {}
    if variant == "boundary":
        cfg["improvements"] = {"boundary": {"weight": run.get("boundary_weight", 0.2),
                                              "radius": run.get("boundary_radius", 1)}}
    return resolve_improvement_spec(variant, cfg)


def canonical_run(run):
    if "config" not in run or "contract" not in run:
        return run
    spec = checkpoint_spec(run)
    cfg = dict(run["config"])
    cfg.pop("improvements", None)  # resolved values are compared below
    training = dict(cfg.get("training", {}))
    training.setdefault("spatial_transform_mode", "case_before_crop" if spec["variant"] == "global-context"
                        else "patch_after_crop")
    cfg["training"] = training
    return {**run, "config": cfg, "spec_version": 1, "improvement_spec": spec}
