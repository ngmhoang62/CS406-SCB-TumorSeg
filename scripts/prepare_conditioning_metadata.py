"""Build an auditable timing sidecar without modifying the split or NPZ data."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.timing import parse_timing


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(excel, splits, output):
    clinical = pd.read_excel(excel, sheet_name="dataset_info")
    cohort = pd.read_csv(splits, dtype={"patient_id": str})
    required_clinical = {"patient_id", "acquisition_times"}
    if not required_clinical.issubset(clinical.columns) or not {"patient_id", "split", "dataset"}.issubset(cohort.columns):
        raise ValueError("Input files lack required patient, timing, split or dataset columns")
    for label, frame in (("clinical", clinical), ("split", cohort)):
        if frame.patient_id.isna().any():
            raise ValueError(f"{label} contains missing patient IDs")
        frame["_join_id"] = frame.patient_id.astype(str).str.strip().str.casefold()
        if (frame._join_id == "").any() or frame._join_id.duplicated().any():
            raise ValueError(f"{label} contains empty or duplicate patient IDs")
    merged = cohort.merge(clinical[["_join_id", "acquisition_times"]], on="_join_id", how="left",
                          validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("Some split patients have no clinical record")
    if Path(output).resolve() in {Path(excel).resolve(), Path(splits).resolve()}:
        raise ValueError("Sidecar must be separate from input files")
    parsed = merged.acquisition_times.map(parse_timing)
    merged["pre_post1_seconds"] = parsed.map(lambda x: x[0])
    merged["timing_missing"] = parsed.map(lambda x: int(x[0] is None))
    merged["reason"] = parsed.map(lambda x: x[1])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    merged[["patient_id", "pre_post1_seconds", "timing_missing"]].to_csv(output, index=False)
    coverage = merged.groupby(["dataset", "split", "reason"], dropna=False).size().reset_index(name="count")
    audit = {"schema": "timing_v1", "units": "seconds", "source_sha256": digest(excel),
             "split_sha256": digest(splits), "sidecar_sha256": digest(output),
             "cases": len(merged), "observed": int((merged.timing_missing == 0).sum()),
             "coverage": coverage.to_dict("records")}
    output.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main():
    from src.utils.config import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    output = args.output or Path(cfg["paths"].get("conditioning_metadata_csv", ROOT / "data/metadata/conditioning_metadata_v1.csv"))
    print(json.dumps(prepare(cfg["paths"]["clinical_excel"], cfg["paths"]["splits_metadata_csv"], output), indent=2))


if __name__ == "__main__":
    main()
