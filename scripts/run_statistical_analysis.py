"""Build the report tables from evaluation metrics.csv files (CPU only, no model is loaded)."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import statistics
from src.utils.config import load_config


def load_runs(outputs_dir, models, ip, split, metadata, expected_ids):
    """Return {(model, "Raw" | "PP"): frame}; refuse partial or mismatched evaluations."""
    runs, signatures = {}, set()
    for model in models:
        for variant, name in (("Raw", split), ("PP", f"{split}_postprocessed")):
            folder = Path(outputs_dir) / f"{model}_{ip}" / name
            if not (folder / "metrics.csv").is_file():
                print(f"[WARN] missing {folder / 'metrics.csv'}", flush=True)
                continue
            frame = statistics.load_metrics(folder)
            if set(frame.patient_id) != expected_ids:
                raise ValueError(f"{folder}: metrics do not cover exactly the {len(expected_ids)} "
                                 f"{split} patients (found {len(frame)})")
            lock = folder / "evaluation_config.json"
            if lock.is_file():
                data = json.loads(lock.read_text(encoding="utf-8"))
                if "data_signature" in data:
                    signatures.add((data.get("data_signature"), data.get("ip")))
            runs[model, variant] = statistics.attach_metadata(frame, metadata)
    if len(signatures) > 1:
        raise ValueError("Runs were evaluated on different datasets or inputs")
    return runs


def analyze(args):
    splits = pd.read_csv(args.splits_csv, dtype={"patient_id": str})
    expected = set(splits.loc[splits.split == args.split, "patient_id"])
    metadata = statistics.load_metadata(args.clinical_excel, args.splits_csv)
    runs = load_runs(args.outputs_dir, args.models, args.ip, args.split, metadata, expected)
    if not runs:
        raise SystemExit(f"No metrics found. Run evaluate --split {args.split} first "
                         f"(expected {args.outputs_dir}/<MODEL>_{args.ip}/{args.split}/metrics.csv).")

    destination = Path(args.analysis_dir)
    destination.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.split == "test" else f"_{args.split}"
    sections = [f"# Phase 4 summary tables ({args.split}, {len(expected)} patients)",
                "HD95 statistics use finite cases only (paired HD95 tests use cases finite in both "
                "runs); `HD95 = inf` counts cases with an empty prediction or reference. Deltas are "
                "candidate minus control. P-values are not corrected for multiple comparisons, so "
                "subgroup tests are exploratory."]

    ablation_path = Path(args.postprocessing_dir) / "val_ablation.csv"
    if ablation_path.is_file():
        ablation = pd.read_csv(ablation_path)
        ablation.to_csv(destination / "table1_val_pp_ablation.csv", index=False)
        rows = ablation.round(4).astype(object).where(ablation.notna(), "n/a").to_numpy().tolist()
        sections += ["## Table 1 · Post-processing ablation (validation)",
                     statistics.markdown_table(list(ablation.columns), rows)]
    else:
        print(f"[WARN] table 1 skipped: missing {ablation_path}", flush=True)

    main = statistics.main_table(runs)
    main.to_csv(destination / f"table2_{args.split}_main.csv", index=False)
    subgroups = statistics.subgroup_table(runs)
    subgroups.to_csv(destination / f"table3_{args.split}_subgroups.csv", index=False)
    paired = statistics.paired_table(runs)
    sections += [f"## Table 2 · Overall results ({args.split})",
                 statistics.summary_markdown(main, ["model", "postprocessing"])]
    if len(paired):
        paired.to_csv(destination / f"paired_tests{suffix}.csv", index=False)
        sections += ["## Paired tests (cohort-stratified bootstrap, Wilcoxon signed-rank)",
                     statistics.paired_markdown(paired)]
    sections += [f"## Table 3 · Subgroups ({args.split})",
                 statistics.summary_markdown(subgroups, ["model", "postprocessing", "axis", "group"])]
    summary = destination / f"summary_tables{suffix}.md"
    summary.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
    print(f"Wrote {summary}", flush=True)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--outputs-dir", type=Path, help="Folder holding <MODEL>_<IP>/<split>/")
    parser.add_argument("--analysis-dir", type=Path, default=PROJECT_ROOT / "outputs/analysis")
    parser.add_argument("--postprocessing-dir", type=Path,
                        default=PROJECT_ROOT / "outputs/postprocessing")
    parser.add_argument("--clinical-excel", type=Path)
    parser.add_argument("--splits-csv", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--models", nargs="+", choices=["M1", "M2", "M3"], default=["M1", "M2", "M3"])
    parser.add_argument("--ip", choices=["IP1", "IP2", "IP3"], default="IP3")
    args = parser.parse_args(argv)
    paths = load_config(args.config)["paths"]
    args.outputs_dir = args.outputs_dir or Path(paths["outputs_dir"])
    args.clinical_excel = args.clinical_excel or Path(paths["clinical_excel"])
    args.splits_csv = args.splits_csv or Path(paths["splits_metadata_csv"])
    analyze(args)


if __name__ == "__main__":
    main()
