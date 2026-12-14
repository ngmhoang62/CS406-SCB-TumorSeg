"""Entry point for preprocessing, baseline training, selection and inference."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import time
from importlib.metadata import version

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.datasets import MAMA_MIA_Dataset, build_loaders
from src.datasets.mama_mia import LoadNPZd
from src.engine import LinearWarmupCosineAnnealingLR, Trainer
from src.engine.inference import predict_logits, write_prediction
from src.evaluation.metrics import segmentation_metrics
from src.datasets.metadata import timing_vectors, inference_timing
from src.models.improvements import resolve_improvement_spec, checkpoint_spec, canonical_run
from src.evaluation.reporting import case_diagnostics, grouped_metrics, train_volume_quartile, peak_ram, permute_observed
from src.losses import BoundaryAuxiliaryLoss, DiceBCELoss
from src.models import MODEL_VARIANTS, build_model, validate_patch_size
from src.preprocessing import CONTRACT_VERSION, preprocess_case, run_step1_pipeline, save_case
from src.utils.config import load_config, now_gmt7, resolve_device, seed_everything


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def preprocessing_signature(cfg):
    paths = cfg["paths"]
    return {
        "contract": CONTRACT_VERSION,
        "preprocessing": cfg["preprocessing"],
        "metadata_sha256": file_digest(paths["splits_metadata_csv"]),
        "raw_images_dir": paths["raw_images_dir"],
        "raw_expert_seg_dir": paths["raw_expert_seg_dir"],
    }


def preprocess(args, cfg):
    paths = cfg["paths"]
    options = cfg["preprocessing"]
    metadata_path = Path(paths["splits_metadata_csv"])
    if args.rebuild_splits or not metadata_path.exists():
        run_step1_pipeline(
            paths["clinical_excel"], paths["official_splits_csv"], metadata_path,
            val_ratio=options["val_ratio"], seed=cfg["project"]["seed"],
        )
    metadata = pd.read_csv(metadata_path)
    if not {"patient_id", "split"}.issubset(metadata):
        raise ValueError("Metadata requires patient_id and split")
    if metadata.patient_id.duplicated().any() or not metadata.split.isin(["train", "val", "test"]).all():
        raise ValueError("Metadata contains duplicate patients or invalid splits")
    destination = Path(paths["processed_npz_dir"])
    signature = preprocessing_signature(cfg)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise ValueError("Preprocessing settings changed; choose a fresh processed_npz_dir")
    destination.mkdir(parents=True, exist_ok=True)
    # An interrupted rebuild must not look like a completed training dataset.
    save_json(manifest_path, {"signature": signature, "processed": [], "errors": {},
                              "complete": False})
    # Case-insensitive discovery also supports the lowercase MAMA-MIA release.
    folders = {p.name.lower(): p for p in Path(paths["raw_images_dir"]).iterdir() if p.is_dir()}
    masks = {p.name.lower(): p for p in Path(paths["raw_expert_seg_dir"]).glob("*.nii.gz")}
    processed, errors, case_hashes = [], {}, {}
    for index, case_id in enumerate(metadata.patient_id.astype(str), 1):
        try:
            folder = folders.get(case_id.lower(), Path(paths["raw_images_dir"]))
            phases = [p for p in sorted(folder.glob("*_[0-9][0-9][0-9][0-9].nii.gz"))
                      if p.name.rsplit("_", 1)[0].lower() == case_id.lower()]
            expert = masks.get(f"{case_id.lower()}.nii.gz")
            if expert is None:
                raise FileNotFoundError(f"Expert mask missing for {case_id}")
            phase_signature = [
                [str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in phases
            ]
            source_signature = json.dumps({
                "phases": phase_signature,
                "mask": [str(expert.resolve()), expert.stat().st_size, expert.stat().st_mtime_ns],
            }, sort_keys=True)
            target = destination / f"{case_id}.npz"
            reuse = False
            if target.exists() and not args.overwrite:
                try:
                    with np.load(target, allow_pickle=False) as data:
                        reuse = ("source_signature" in data and
                                 str(data["source_signature"]) == source_signature and
                                 str(data["preprocessing_signature"]) == json.dumps(signature, sort_keys=True))
                    if reuse:
                        LoadNPZd("IP3")({"npz_path": str(target)})
                except Exception:
                    # Regenerate an incomplete/corrupt case from its raw images.
                    reuse = False
            if not reuse:
                data = preprocess_case(phases, expert, tuple(options["spacing"]),
                                       options["zscore_eps"], options["output_dtype"])
                data["source_signature"] = np.array(source_signature)
                data["preprocessing_signature"] = np.array(json.dumps(signature, sort_keys=True))
                save_case(target, data)
            case_hashes[case_id] = file_digest(target)
            processed.append(case_id)
            print(f"[{index}/{len(metadata)}] {case_id} {'reused' if reuse else 'processed'}", flush=True)
        except Exception as exc:
            errors[case_id] = f"{type(exc).__name__}: {exc}"
            print(f"[{index}/{len(metadata)}] {case_id} FAILED {exc}", flush=True)
    save_json(manifest_path, {"signature": signature, "processed": processed,
                              "errors": errors, "complete": not errors,
                              "case_sha256": case_hashes})
    if errors:
        raise RuntimeError(f"{len(errors)} cases failed; see {manifest_path}. Rerun to retry.")


def data_signature(cfg):
    manifest = Path(cfg["paths"]["processed_npz_dir"]) / "manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("Run preprocess first; processed dataset manifest is missing")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not data.get("complete") or data["errors"] or data["signature"] != preprocessing_signature(cfg):
        raise ValueError("Processed dataset is incomplete or its settings/metadata differ")
    expected = set(pd.read_csv(cfg["paths"]["splits_metadata_csv"]).patient_id.astype(str))
    if set(data["processed"]) != expected:
        raise ValueError("Processed manifest does not cover every metadata patient")
    if set(data.get("case_sha256", {})) != expected:
        raise ValueError("Run preprocess again to record all processed case checksums")
    return file_digest(manifest)


def manifest_matches_signature(cfg, target_signature, ref_paths=None):
    """Verify local dataset completeness, allowing cross-OS raw path differences when manifest hashes match."""
    if data_signature(cfg) == target_signature:
        return True
    if not ref_paths or "raw_images_dir" not in ref_paths or "raw_expert_seg_dir" not in ref_paths:
        return False
    manifest = Path(cfg["paths"]["processed_npz_dir"]) / "manifest.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    reconstructed = copy.deepcopy(data)
    reconstructed["signature"]["raw_images_dir"] = str(ref_paths["raw_images_dir"])
    reconstructed["signature"]["raw_expert_seg_dir"] = str(ref_paths["raw_expert_seg_dir"])
    formatted = json.dumps(reconstructed, indent=2)
    return any(
        hashlib.sha256(text.encode("utf-8")).hexdigest() == target_signature
        for text in (formatted, formatted.replace("\n", "\r\n"))
    )


def resolve_ip(value, cfg):
    if value != "selected":
        return value
    path = Path(cfg["paths"]["outputs_dir"]) / "selected_input.json"
    selection = json.loads(path.read_text(encoding="utf-8"))
    chosen_run = Path(cfg["paths"]["outputs_dir"]) / f"M1_{selection['ip']}"
    chosen_ckpt = chosen_run / "best.pt"
    if selection["data_signature"] != data_signature(cfg):
        ref_paths = None
        if chosen_ckpt.exists():
            ckpt = torch.load(chosen_ckpt, map_location="cpu", weights_only=True)
            ref_paths = ckpt.get("run_config", {}).get("config", {}).get("paths")
        if not manifest_matches_signature(cfg, selection["data_signature"], ref_paths):
            raise ValueError("Input selection belongs to a different processed dataset")
    if file_digest(chosen_ckpt) != selection["checkpoint_sha256"]:
        raise ValueError("Selected M1 checkpoint changed; repeat input selection")
    return selection["ip"]


def run_directory(cfg, model, ip, variant="baseline"):
    name = f"{model}_{ip}"
    if variant != "baseline":
        name += f"_{variant}"
    return Path(cfg["paths"]["outputs_dir"]) / name


def _resolve_cache_rate(requested_rate, ip_mode, cache_dtype, boundary_aux, case_first=False):
    rate = max(0.0, min(1.0, float(requested_rate)))
    if rate <= 0.0:
        return 0.0
    try:
        import psutil
        mem = psutil.virtual_memory()
        total_gb = mem.total / (1024 ** 3)
        avail_gb = mem.available / (1024 ** 3)
    except Exception:
        return rate
    channels = 2 if ip_mode in {"IP3", "IP3_multi"} else 1
    if cache_dtype == "float16":
        est_gb = 34.0 if channels == 1 else 62.0
        if boundary_aux:
            est_gb += 14.0
    else:
        est_gb = 72.0 if channels == 1 else 120.0
        if boundary_aux:
            est_gb += 24.0
    reserve_total = 27.0 if case_first else 19.0
    reserve_avail = 21.0 if case_first else 13.0
    safe_budget_gb = max(0.0, min(total_gb - reserve_total, avail_gb - reserve_avail))
    if safe_budget_gb <= 0.0:
        return 0.0
    return round(min(rate, safe_budget_gb / est_gb), 2)


def train(args, cfg):
    cfg = copy.deepcopy(cfg)
    if getattr(args, "outputs_dir", None) is not None:
        cfg["paths"]["outputs_dir"] = str(args.outputs_dir)
    if getattr(args, "spatial_transform_mode", None) is not None:
        cfg["training"]["spatial_transform_mode"] = str(args.spatial_transform_mode)
    if getattr(args, "batch_size", None) is not None:
        cfg["training"]["batch_size"] = int(args.batch_size)
    if getattr(args, "sw_batch_size", None) is not None:
        cfg["training"]["sw_batch_size"] = int(args.sw_batch_size)
    if getattr(args, "grad_accum", None) is not None:
        cfg["training"]["grad_accum_steps"] = int(args.grad_accum)
    variant = getattr(args, "variant", "baseline")
    if variant != "baseline" and args.ip != "IP3":
        raise ValueError("Improvement experiments require explicit --ip IP3")
    ip = resolve_ip(args.ip, cfg)
    if args.model != "M1":
        selected_ip = resolve_ip("selected", cfg)
        if ip != selected_ip:
            raise ValueError(f"Backbone comparison must use selected input {selected_ip}")
    training = cfg["training"]
    grad_accum_steps = int(training.get("grad_accum_steps", 1))
    patch_size = tuple(training["patch_size"])
    validate_patch_size(args.model, patch_size, cfg["model"])
    spec = resolve_improvement_spec(variant, cfg)
    if variant == "boundary":
        overrides = {key: getattr(args, "boundary_" + key, None) for key in ("weight", "radius")}
        options = {**cfg.get("improvements", {}).get("boundary", {}),
                   **{k: v for k, v in overrides.items() if v is not None}}
        spec = resolve_improvement_spec(variant, {**cfg, "improvements": {"boundary": options}})
    signature = data_signature(cfg)
    directory = run_directory(cfg, args.model, ip, variant)
    stats, vectors = None, None
    if variant.startswith("meta-"):
        previous = next((directory / name for name in ("last.pt", "best.pt") if (directory / name).exists()), None)
        if previous:
            stats = torch.load(previous, map_location="cpu", weights_only=True)["run_config"]["metadata_stats"]
            check_stats_file(directory, stats)
        vectors, stats = timing_vectors(cfg["paths"], stats)
    summary_path = directory / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected = {"model": args.model, "ip": ip, "contract": CONTRACT_VERSION,
                    "data_signature": signature, "config": cfg,
                    "improvement_spec": spec, "spec_version": 1}
        if variant != "baseline":
            expected["variant"] = variant
        if variant == "boundary":
            expected.update(boundary_weight=spec["weight"], boundary_radius=spec["radius"])
        if stats is not None:
            expected["metadata_stats"] = stats
        if (_is_completed_run(summary, training["epochs"], expected)
                and canonical_run(summary.get("run_config", {})) == canonical_run(expected)):
            print(f"[{now_gmt7()}] [SKIP] {directory.name} completed", flush=True)
            return
    device = resolve_device(args.device)
    model = build_model(args.model, ip_mode=ip, config=cfg["model"], patch_size=patch_size,
                        variant=variant, improvement_spec=spec).to(device)
    boundary_aux = variant == "boundary"
    boundary_weight = spec.get("weight", 0.2)
    boundary_radius = spec.get("radius", 1)
    criterion = BoundaryAuxiliaryLoss(boundary_weight) if boundary_aux else DiceBCELoss()
    cache_dtype = training.get("cache_dtype", "float32")
    spatial_mode = training.get(
        "spatial_transform_mode",
        "case_before_crop" if variant == "global-context" else "patch_after_crop",
    )
    effective_cache_rate = _resolve_cache_rate(
        training["cache_rate"], ip, cache_dtype, boundary_aux,
        case_first=(spatial_mode == "case_before_crop"),
    )
    val_interval = training.get("val_interval", 1)
    early_patience = training.get("early_stopping_patience", 0)
    early_min_ep = training.get("early_stopping_min_epochs", 0)
    print(
        f"[{now_gmt7()}] [TRAIN] {args.model}/{ip}/{variant} | device={device} | "
        f"batch={training['batch_size']}x{training['patches_per_case']} (accum={grad_accum_steps}) | "
        f"mode={spatial_mode} | val_interval={val_interval} (sw_batch={training['sw_batch_size']}, overlap={training['sw_overlap']}) | "
        f"early_stop={early_patience} (min_ep={early_min_ep}) | "
        f"cache_rate={effective_cache_rate} ({cache_dtype})",
        flush=True,
    )
    loaders = build_loaders(
        cfg["paths"]["splits_metadata_csv"], cfg["paths"]["processed_npz_dir"],
        ip_mode=ip, batch_size=training["batch_size"], patch_size=patch_size,
        num_workers=cfg["project"]["num_workers"], cache_rate=effective_cache_rate,
        seed=cfg["project"]["seed"],
        positive_patch_probability=training["positive_patch_probability"],
        patches_per_case=training["patches_per_case"],
        boundary_aux=boundary_aux, boundary_radius=boundary_radius, cache_dtype=cache_dtype, metadata_vectors=vectors,
        metadata_dropout=spec.get("dropout_probability", 0),
        spatial_transform_mode=spatial_mode,
        context_max_dim=spec.get("max_input_dim"),
        cache_num_workers=training.get("cache_num_workers"), val_num_workers=training.get("val_num_workers", 0),
    )
    adamw_kwargs = {"lr": training["lr"], "weight_decay": training["weight_decay"]}
    if device.type == "cuda":
        adamw_kwargs["fused"] = True
    optimizer = torch.optim.AdamW(model.parameters(), **adamw_kwargs)
    scheduler = LinearWarmupCosineAnnealingLR(
        optimizer, warmup_epochs=training["warmup_epochs"], max_epochs=training["epochs"])
    trainer = Trainer(
        model, optimizer, criterion, scheduler, device=device,
        use_amp=training["use_amp"], val_roi_size=patch_size,
        sw_batch_size=training["sw_batch_size"], sw_overlap=training["sw_overlap"],
        prob_threshold=cfg["inference"]["threshold"],
        val_interval=val_interval,
        early_stopping_patience=early_patience,
        early_stopping_min_epochs=early_min_ep,
        save_last_every=training.get("save_last_every", 1),
        grad_accum_steps=grad_accum_steps,
    )
    run_config = {"model": args.model, "ip": ip, "contract": CONTRACT_VERSION,
                  "data_signature": signature, "config": cfg}
    if variant != "baseline":
        run_config["variant"] = variant
    if boundary_aux:
        run_config.update(boundary_weight=boundary_weight, boundary_radius=boundary_radius)
    run_config.update(improvement_spec=spec, spec_version=1)
    if stats is not None:
        run_config["metadata_stats"] = stats
    resolved = directory / "resolved_experiment.json"
    if resolved.exists() and canonical_run(json.loads(resolved.read_text(encoding="utf-8"))["run_config"]) != canonical_run(run_config):
        raise ValueError("Run directory already holds a different experiment")
    # Check legacy runs before writing any artifacts.
    for name in ("last.pt", "best.pt"):
        if (directory / name).exists():
            old = torch.load(directory / name, map_location="cpu", weights_only=True)["run_config"]
            if canonical_run(old) != canonical_run(run_config):
                raise ValueError("Checkpoint configuration differs; use a fresh output directory")
            break
    if stats is not None:
        save_json(directory / "metadata_stats.json", stats)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    provenance = {"commit": commit, "seed": cfg["project"]["seed"], "device": str(device),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "dependencies": {p: version(p) for p in ("torch", "monai", "dynamic-network-architectures",
                                                           "numpy", "SimpleITK", "pandas", "scipy")}}
    if resolved.exists():
        provenance = json.loads(resolved.read_text(encoding="utf-8"))["provenance"]
    save_json(resolved, {"run_config": run_config, "provenance": provenance})
    history = trainer.fit(loaders["train"], loaders["val"], training["epochs"], directory,
                          run_config=run_config, provenance=provenance)
    profile_path = directory / "resource_profile.json"
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    if "train_peak_vram_bytes" in history:
        profile.update(context_encodes=int(history.context_encodes.sum()),
                       train_peak_vram_bytes=int(history.train_peak_vram_bytes.max()),
                       train_median_seconds_per_step=float(history.train_seconds_per_step.median()))
    profile.update(parameters=provenance["parameters"], device=str(device), peak_process_ram_bytes=peak_ram())
    save_json(profile_path, profile)


def check_stats_file(directory, stats):
    path = directory / "metadata_stats.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != stats:
        raise ValueError("Timing statistics differ from the checkpoint")


def json_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _is_completed_run(summary, expected_epochs, run_cfg):
    if not summary.get("completed"):
        return False
    last = summary.get("last_epoch")
    if summary.get("stopped_early"):
        settings = run_cfg.get("config", {}).get("training", {})
        return settings.get("early_stopping_patience", 0) > 0 and settings.get("early_stopping_min_epochs", 0) <= last <= expected_epochs
    return last == expected_epochs


def select_input(args, cfg):
    signature = data_signature(cfg)
    candidates = []
    for ip in ("IP1", "IP2", "IP3"):
        directory = run_directory(cfg, "M1", ip)
        summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        expected = {"model": "M1", "ip": ip, "contract": CONTRACT_VERSION,
                    "data_signature": signature, "config": cfg}
        if not _is_completed_run(summary, cfg["training"]["epochs"], expected):
            raise ValueError(f"{ip} training is incomplete")
        if any(canonical_run(run) != canonical_run(expected) for run in (summary["run_config"], checkpoint["run_config"])):
            raise ValueError(f"{ip} configuration/data differ from this comparison")
        score = float(checkpoint["val_dice"])
        if not np.isfinite(score) or score != summary["best_val_dice"]:
            raise ValueError(f"{ip} summary/checkpoint score mismatch")
        candidates.append({"ip": ip, "val_dice": score,
                           "checkpoint_sha256": file_digest(directory / "best.pt")})
    # Stable tie breaking follows IP1, IP2, IP3.
    best = max(candidates, key=lambda item: item["val_dice"])
    selection = {**best, "data_signature": signature, "candidates": candidates}
    save_json(Path(cfg["paths"]["outputs_dir"]) / "selected_input.json", selection)
    print(json.dumps(selection, indent=2))


def load_run(args, cfg, verify_dataset=True, require_completed=False):
    variant = getattr(args, "variant", "baseline")
    ip = resolve_ip(args.ip, cfg)
    directory = run_directory(cfg, args.model, ip, variant)
    checkpoint_path = directory / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    run = checkpoint["run_config"]
    if run.get("variant", "baseline") != variant:
        raise ValueError("Checkpoint model variant differs from the requested experiment")
    if run["model"] != args.model or run["ip"] != ip or run["contract"] != CONTRACT_VERSION:
        raise ValueError("Checkpoint architecture/input contract differs")
    if verify_dataset and not manifest_matches_signature(
        cfg, run["data_signature"], run.get("config", {}).get("paths")
    ):
        raise ValueError("Checkpoint belongs to a different processed dataset")
    if require_completed:
        summary_path = directory / "run_summary.json"
        if not summary_path.exists():
            raise ValueError("Test requires a completed training run")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        expected_epochs = run["config"]["training"]["epochs"]
        if (not _is_completed_run(summary, expected_epochs, run)
                or canonical_run(summary.get("run_config", {})) != canonical_run(run)
                or summary.get("best_val_dice") != checkpoint["val_dice"]):
            raise ValueError("Training summary does not match the completed run and best checkpoint")
    saved_cfg = run["config"]
    spec = checkpoint_spec(run)
    device = resolve_device(args.device)
    model = build_model(args.model, ip_mode=ip, config=saved_cfg["model"],
                        patch_size=saved_cfg["training"]["patch_size"], variant=variant, improvement_spec=spec)
    if variant.startswith("meta-") and verify_dataset:
        check_stats_file(directory, run["metadata_stats"])
    model.improvement_spec = spec
    model.metadata_stats = run.get("metadata_stats")
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, saved_cfg, ip, directory, device, file_digest(checkpoint_path)


def evaluate(args, cfg):
    cfg = copy.deepcopy(cfg)
    if getattr(args, "outputs_dir", None) is not None:
        cfg["paths"]["outputs_dir"] = str(args.outputs_dir)
    model, saved_cfg, ip, directory, device, checkpoint_hash = load_run(
        args, cfg, require_completed=args.split == "test")
    variant = getattr(args, "variant", "baseline")
    if (args.split == "test" and variant == "baseline" and args.model != "M1"
            and ip != resolve_ip("selected", cfg)):
        raise ValueError("Test requires the input selected using validation")
    settings = saved_cfg["training"]
    eval_overlap = saved_cfg["inference"].get("sw_overlap", settings["sw_overlap"])
    sw_batch_size = getattr(args, "sw_batch_size", None)
    if sw_batch_size is None:
        sw_batch_size = settings["sw_batch_size"]
    if sw_batch_size < 1:
        raise ValueError("sw-batch-size must be positive")
    use_amp = bool(getattr(args, "use_amp", False) and device.type == "cuda" and torch.cuda.is_bf16_supported())
    stitch_on_device = device.type == "cuda" and torch.cuda.get_device_properties(device).total_memory >= 10 * 1024**3
    threshold = saved_cfg["inference"]["threshold"]
    paths = cfg["paths"]
    dataset = MAMA_MIA_Dataset(paths["splits_metadata_csv"], paths["processed_npz_dir"], args.split, ip)
    destination = directory / args.split
    destination.mkdir(parents=True, exist_ok=True)
    vectors, stats = None, model.metadata_stats
    if stats is not None:
        vectors, _ = timing_vectors(paths, stats)
    diagnostics = getattr(args, "timing_diagnostics", False)
    if diagnostics and stats is None:
        raise ValueError("Timing diagnostics require a metadata variant")
    signature = data_signature(cfg)
    size_path = directory / "train_size_threshold.json"
    if size_path.exists():
        size_record = json.loads(size_path.read_text())
        if size_record["data_signature"] != signature:
            raise ValueError("Training size threshold belongs to another dataset")
    else:
        size_record = {"data_signature": signature, "quartile_mm3": train_volume_quartile(paths)}
        save_json(size_path, size_record)
    quartile = size_record["quartile_mm3"]
    lock = {"checkpoint_sha256": checkpoint_hash, "ip": ip, "threshold": threshold,
            "patch_size": settings["patch_size"], "overlap": eval_overlap,
            "sw_batch_size": settings["sw_batch_size"], "data_signature": signature,
            "spec_sha256": json_hash(model.improvement_spec), "small_threshold_mm3": quartile}
    if variant != "baseline":
        lock["variant"] = variant
    if stats is not None:
        lock.update(metadata_stats_sha256=json_hash(stats), sidecar_sha256=stats["sidecar_sha256"])
    lock_path = destination / "evaluation_config.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
        raise ValueError("Evaluation output already belongs to a different locked checkpoint")
    save_json(lock_path, lock)

    conditions = {"observed": vectors}
    if diagnostics:
        conditions["all_missing"] = {i: [0., 1.] for i in vectors}
        for seed in range(20):
            conditions[f"permutation_{seed:02d}"] = permute_observed(dataset.metadata, vectors, seed)
    gates_requested = getattr(args, "gate_diagnostics", False)
    if gates_requested and variant != "dual-gated":
        raise ValueError("Gate diagnostics require --variant dual-gated")
    gate_records = []
    deltas = []
    for condition, inputs in conditions.items():
        records = []
        folder = destination if condition == "observed" else destination / "diagnostics" / condition
        folder.mkdir(parents=True, exist_ok=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for index in range(len(dataset)):
            item = dataset[index]
            case_id = str(item["patient_id"])
            timing = torch.tensor([inputs[case_id]], dtype=torch.float32) if inputs is not None else None
            start = time.perf_counter()
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = predict_logits(model, item["image"].unsqueeze(0), device,
                                        settings["patch_size"], sw_batch_size,
                                        eval_overlap, metadata=timing,
                                        stitch_on_device=stitch_on_device)
            elapsed = time.perf_counter() - start
            probability = logits[0, 0].float().sigmoid().cpu().numpy()
            prediction = (probability >= threshold).astype(np.uint8)
            truth = item["mask"][0].numpy()
            with np.load(Path(paths["processed_npz_dir"]) / f"{case_id}.npz") as geometry:
                scores = segmentation_metrics(prediction, truth, geometry["spacing"][::-1])
                scores.update(case_diagnostics(prediction, truth, geometry["spacing"], quartile))
                if condition == "observed":
                    write_prediction(probability, geometry, destination / f"{case_id}_prob.nii.gz")
                    write_prediction(prediction, geometry, destination / f"{case_id}_mask.nii.gz")
            if inputs is not None:
                scores["timing_group"] = "missing" if vectors[case_id][1] else "observed"
            if gates_requested:
                # Fixed central patch independent of labels and predictions.
                from monai.transforms import ResizeWithPadOrCrop
                central = ResizeWithPadOrCrop(settings["patch_size"])(item["image"])
                gate_records.extend({"patient_id": case_id, **row} for row in
                                    model.gate_statistics(central.unsqueeze(0).to(device)))
            records.append({"patient_id": case_id, "dataset": item["dataset"], "seconds": elapsed, **scores})
            print(f"[{index + 1}/{len(dataset)}] {condition} {case_id} Dice={scores['dice']:.4f}", flush=True)
        frame = pd.DataFrame(records)
        frame.to_csv(folder / "metrics.csv", index=False)
        for key, name in (("dataset", "cohort"), ("size_group", "size"), ("timing_group", "timing")):
            if key in frame:
                grouped_metrics(frame, key).to_csv(folder / f"metrics_by_{name}.csv", index=False)
        if condition == "observed":
            reference = frame.set_index("patient_id")
            profile_path = directory / "resource_profile.json"
            profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
            profile[args.split] = {"median_seconds": frame.seconds.median(), "p95_seconds": frame.seconds.quantile(.95),
                                   "peak_process_ram_bytes": peak_ram(),
                                   "peak_infer_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
            save_json(profile_path, profile)
        else:
            paired = frame.set_index("patient_id").loc[reference.index]
            hd = paired.hd95_mm.to_numpy()
            ref_hd = reference.hd95_mm.to_numpy()
            finite = np.isfinite(hd) & np.isfinite(ref_hd)
            deltas.append({"condition": condition, "cases": len(frame),
                           "mean_delta_dice": float((paired.dice-reference.dice).mean()),
                           "mean_hd95_mm": hd.mean(), "hd95_inf_cases": int(np.isinf(hd).sum()),
                           "paired_finite_cases": int(finite.sum()),
                           "paired_finite_delta_hd95_mm": (hd[finite]-ref_hd[finite]).mean() if finite.any() else np.nan})
    if gate_records:
        pd.DataFrame(gate_records).to_csv(destination / "gate_statistics_center_patch.csv", index=False)
    if diagnostics:
        pd.DataFrame(deltas).to_csv(destination / "diagnostics" / "summary.csv", index=False)


def infer(args, cfg):
    cfg = copy.deepcopy(cfg)
    if getattr(args, "outputs_dir", None) is not None:
        cfg["paths"]["outputs_dir"] = str(args.outputs_dir)
    model, saved_cfg, ip, _, device, checkpoint_hash = load_run(args, cfg, verify_dataset=False)
    item = LoadNPZd(ip, require_mask=False)({"npz_path": str(args.case)})
    settings = saved_cfg["training"]
    eval_overlap = saved_cfg["inference"].get("sw_overlap", settings["sw_overlap"])
    timing = None
    metadata_path = getattr(args, "metadata_json", None)
    if model.metadata_stats is not None:
        timing = inference_timing(metadata_path, model.metadata_stats)
    elif metadata_path is not None:
        raise ValueError("--metadata-json requires a timing-conditioned checkpoint")
    with torch.inference_mode():
        logits = predict_logits(model, item["image"].unsqueeze(0), device,
                                settings["patch_size"], settings["sw_batch_size"],
                                eval_overlap, metadata=timing,
                                stitch_on_device=(device.type == "cuda"))
    probability = logits[0, 0].float().sigmoid().cpu().numpy()
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "inference_record.json",
              {"case": str(args.case), "variant": model.improvement_spec["variant"],
               "timing_missing": bool(timing[0, 1]) if timing is not None else None,
               "checkpoint_sha256": checkpoint_hash, "spec_sha256": json_hash(model.improvement_spec)})
    with np.load(args.case, allow_pickle=False) as geometry:
        write_prediction(probability, geometry, destination / "probability.nii.gz")
        mask = (probability >= saved_cfg["inference"]["threshold"]).astype(np.uint8)
        write_prediction(mask, geometry, destination / "mask.nii.gz")


def smoke_test(args, cfg):
    from scripts.smoke_baseline import run_smoke_test

    if resolve_device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(json.dumps(run_smoke_test(args.device, improvements=getattr(args, "improvements", False)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_config.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    smoke = subparsers.add_parser("smoke-test", help="Synthetic NIfTI to train/validation/export on CPU or CUDA")
    smoke.add_argument("--device", default=None)
    smoke.add_argument("--improvements", action="store_true", help="Exercise all five improvement branches, resume and mask-free inference")
    smoke.set_defaults(handler=smoke_test)
    prep = subparsers.add_parser("preprocess", help="All phases to full-volume two-channel cases")
    prep.add_argument("--rebuild-splits", action="store_true")
    prep.add_argument("--overwrite", action="store_true")
    prep.set_defaults(handler=preprocess)
    training = subparsers.add_parser("train", help="Train or resume a baseline or M1 improvement")
    training.add_argument("--boundary-weight", type=float, default=None,
                          help="Auxiliary loss coefficient for --variant boundary")
    training.add_argument("--boundary-radius", type=int, default=None,
                          help="Boundary band radius in full-volume voxels")
    training.add_argument("--batch-size", type=int, default=None,
                          help="Optional override for training batch_size")
    training.add_argument("--grad-accum", type=int, default=None,
                          help="Optional gradient accumulation steps to preserve effective batch size")
    training.add_argument("--sw-batch-size", type=int, default=None,
                          help="Optional override for sliding-window validation batch_size")
    training.add_argument("--outputs-dir", type=Path, default=None,
                          help="Optional override for outputs_dir")
    training.add_argument("--spatial-transform-mode", choices=["patch_after_crop", "case_before_crop"],
                          default=None, help="Optional override for spatial_transform_mode")
    selection = subparsers.add_parser("select-input", help="Choose IP by M1 validation Dice")
    selection.set_defaults(handler=select_input)
    evaluation = subparsers.add_parser("evaluate", help="Full-volume Dice/HD95 and NIfTI predictions")
    evaluation.add_argument("--gate-diagnostics", action="store_true")
    evaluation.add_argument("--timing-diagnostics", action="store_true")
    evaluation.add_argument("--sw-batch-size", type=int, default=None)
    evaluation.add_argument("--use-amp", action="store_true")
    evaluation.add_argument("--outputs-dir", type=Path, default=None,
                            help="Optional override for outputs_dir")
    evaluation.add_argument("--split", choices=["val", "test"], default="test")
    inference = subparsers.add_parser("infer", help="Predict a processed case without a mask")
    inference.add_argument("--case", type=Path, required=True)
    inference.add_argument("--metadata-json", type=Path)
    inference.add_argument("--outputs-dir", type=Path, default=None,
                           help="Optional override for outputs_dir")
    inference.add_argument("--output", type=Path, required=True)
    for command, handler in ((training, train), (evaluation, evaluate), (inference, infer)):
        command.add_argument("--model", choices=["M1", "M2", "M3"], required=True)
        command.add_argument("--ip", choices=["IP1", "IP2", "IP3", "selected"], default="selected")
        command.add_argument("--device", default=None)
        command.add_argument("--variant", choices=MODEL_VARIANTS, default="baseline")
        command.set_defaults(handler=handler)
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["project"]["seed"])
    args.handler(args, cfg)


if __name__ == "__main__":
    main()
