"""Strict timing sidecar and mask-free inference metadata contract."""

import csv
import hashlib
import json
from pathlib import Path

import torch
from monai.transforms import RandomizableTransform
from .timing import fit_timing_stats, normalize_timing


class DropTiming(RandomizableTransform):
    def __call__(self, item):
        self.randomize(None)
        if self._do_transform:
            return {**item, "metadata": torch.tensor([0., 1.])}
        return item


def timing_vectors(paths, stats=None):
    sidecar = Path(paths.get("conditioning_metadata_csv", "data/metadata/conditioning_metadata_v1.csv"))
    digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    with sidecar.open(encoding="utf-8-sig", newline="") as f:
        raw = list(csv.DictReader(f))
    indexed = {}
    for row in raw:
        key = row["patient_id"].strip().casefold()
        if not key or key in indexed or row["timing_missing"] not in ("0", "1"):
            raise ValueError("Duplicate ID or invalid timing flag in sidecar")
        seconds = row["pre_post1_seconds"].strip()
        if (row["timing_missing"] == "1") != (seconds == ""):
            raise ValueError("Timing missing flag conflicts with seconds")
        indexed[key] = float(seconds) if seconds else None
    with Path(paths["splits_metadata_csv"]).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["patient_id"].strip().casefold() for r in rows]
    if len(set(ids)) != len(ids) or set(ids) != indexed.keys():
        raise ValueError("Split and sidecar must contain identical unique patients")
    for key, row in zip(ids, rows):
        row.update(pre_post1_seconds=indexed[key], timing_missing=indexed[key] is None)
    if stats is None:
        stats = fit_timing_stats(rows, digest)
    if stats["sidecar_sha256"] != digest:
        raise ValueError("Timing sidecar changed since training")
    return {r["patient_id"]: normalize_timing(r["pre_post1_seconds"], stats) for r in rows}, stats


def inference_timing(path, stats):
    data = {} if path is None else json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.keys() - {"pre_post1_seconds", "timing_missing", "unit", "schema"}:
        raise ValueError("Unknown metadata JSON schema")
    if data.get("unit", "seconds") != "seconds" or data.get("schema", "timing_v1") != "timing_v1":
        raise ValueError("Expected timing_v1 in seconds")
    seconds = data.get("pre_post1_seconds")
    if data.get("timing_missing", seconds is None) != (seconds is None):
        raise ValueError("Conflicting timing_missing flag")
    return torch.tensor([normalize_timing(seconds, stats)], dtype=torch.float32)
