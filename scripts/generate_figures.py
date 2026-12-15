"""Render the six report figures from saved runs, predictions and cases (CPU only)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import statistics
from src.postprocessing import postprocess
from src.utils.config import load_config
from src.visualization import figures

INPUT_RUNS = ["M1_IP1", "M1_IP2", "M1_IP3"]
BACKBONE_RUNS = ["M1_IP3", "M2_IP3", "M3_IP3"]
CONTEXT_RUN = "D0_context_control/M1_IP3"
VARIANT_RUNS = {name: f"M1_IP3_{name}" for name in (
    "dual-add", "dual-gated", "boundary", "cse", "meta-concat", "meta-film", "global-context")}
NAMES = ("fig1_input_physics", "fig2_pipeline_overview", "fig3_learning_curves_ablation",
         "fig4_test_error_maps", "fig5_postprocessing_2d_3d", "fig6_subgroup_fairness")
# Multifocal row of the report's Figure 5, chosen to illustrate PP3 rather than to be typical. Of the 65
# multifocal validation cases, PP3 keeps two or more clusters that hit the expert mask in only two:
# DUKE_114 (already the bilateral row) and this one, where PP2 would drop a real focus.
MULTIFOCAL_REPORT_CASE = ("M2", "val", "ISPY2_934906")


class MissingInput(Exception):
    """A figure cannot be drawn yet; the message says what to provide."""


def require(paths):
    missing = [str(path) for path in paths if not Path(path).is_file()]
    if missing:
        raise MissingInput("missing " + ", ".join(missing))


# Loading --------------------------------------------------------------------

def run_folder(args, model, split):
    return args.outputs_dir / f"{model}_{args.ip}" / split


def metrics_with_metadata(args, model, split):
    folder = run_folder(args, model, split)
    require([folder / "metrics.csv"])
    metadata = statistics.load_metadata(args.clinical_excel, args.splits_csv)
    return statistics.attach_metadata(statistics.load_metrics(folder), metadata)


def load_cases(args, case_ids):
    paths = [args.npz_dir / f"{case_id}.npz" for case_id in case_ids]
    require(paths)
    cases = []
    for case_id, path in zip(case_ids, paths):
        with np.load(path, allow_pickle=False) as data:
            cases.append({"id": case_id, "image": data["image"].astype(np.float32),
                          "mask": data["mask"][0].astype(bool), "spacing": data["spacing"]})
    return cases


def read_volume(path, shape):
    import SimpleITK as sitk

    require([path])
    array = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if array.shape != shape:
        raise ValueError(f"{path}: shape {array.shape} does not match the case {shape}")
    return array


# Objective case selection ---------------------------------------------------

def _typical(frame, chosen):
    """Patient whose Dice is closest to the median of the pool."""
    pool = frame.loc[~frame.patient_id.isin(chosen)]
    if pool.empty:
        return None
    distance = (pool.dice - frame.dice.median()).abs()
    return pool.assign(distance=distance).sort_values(["distance", "patient_id"]).patient_id.iloc[0]


def select_error_map_cases(frame):
    """Large unifocal, small, multifocal and the worst remaining case."""
    pools = (("Typical large tumor", frame[(frame.size_group == "other") & (frame.focality == "unifocal")]),
             ("Small tumor (≤ Q25)", frame[frame.size_group == "small"]),
             ("Multifocal", frame[frame.focality == "multifocal"]))
    chosen = {}
    for label, pool in pools:
        case_id = _typical(pool, chosen) if len(pool) else None
        if case_id:
            chosen[case_id] = label
    rest = frame.loc[~frame.patient_id.isin(chosen)]
    if len(rest):
        worst = rest.sort_values(["dice", "hd95_mm", "patient_id"], ascending=[True, False, True])
        chosen[worst.patient_id.iloc[0]] = "Failure case (lowest Dice)"
    return chosen


def select_input_cases(args):
    """One clear solid tumor and one bilateral scan with a busy background, from validation."""
    try:
        frame = metrics_with_metadata(args, args.model, "val")
    except MissingInput:
        # Without predictions: first validation scans of each field of view that exist locally.
        frame = statistics.load_metadata(args.clinical_excel, args.splits_csv)
        splits = pd.read_csv(args.splits_csv, dtype={"patient_id": str})
        available = [p for p in splits.loc[splits.split == "val", "patient_id"]
                     if (args.npz_dir / f"{p}.npz").is_file()]
        frame = frame[frame.patient_id.isin(available)].sort_values("patient_id")
        first = frame[(frame.mri_view == "unilateral") & (frame.focality == "unifocal")].patient_id[:1]
        second = frame[frame.mri_view == "bilateral"].patient_id[:1]
        if not len(first) or not len(second):
            raise MissingInput(f"one unilateral unifocal and one bilateral validation .npz in {args.npz_dir}, "
                               "or pass --fig1-cases")
        return {first.iloc[0]: "Unilateral, unifocal", second.iloc[0]: "Bilateral MRI"}
    solid = frame[(frame.size_group == "other") & (frame.focality == "unifocal")]
    solid = (solid if len(solid) else frame).sort_values(["dice", "patient_id"], ascending=[False, True])
    chosen = {solid.patient_id.iloc[0]: "Well-defined solid tumor"}
    busy = frame[(frame.mri_view == "bilateral") & ~frame.patient_id.isin(chosen)]
    if len(busy):
        busy = busy.sort_values(["fp_components", "dice", "patient_id"], ascending=[False, True, True])
        chosen[busy.patient_id.iloc[0]] = "Bilateral MRI, strong background"
    return chosen


def select_postprocessing_cases(args):
    """The bilateral case helped most by post-processing and the most fragmented multifocal one."""
    raw = metrics_with_metadata(args, args.model, args.fig5_split)
    try:
        processed = metrics_with_metadata(args, args.model, f"{args.fig5_split}_postprocessed")
        gain = raw.set_index("patient_id").hd95_mm - processed.set_index("patient_id").hd95_mm
    except MissingInput:
        gain = raw.set_index("patient_id").hd95_mm
    gain = gain.replace([np.inf, -np.inf], np.nan).dropna()
    chosen = {}
    bilateral = gain[gain.index.isin(raw.patient_id[raw.mri_view == "bilateral"])]
    if len(bilateral):
        chosen[bilateral.sort_index().idxmax()] = "Bilateral MRI with distant false positives"
    multifocal = raw[(raw.focality == "multifocal") & ~raw.patient_id.isin(chosen)]
    model, split, case_id = MULTIFOCAL_REPORT_CASE
    if (args.model, args.fig5_split) == (model, split) and case_id in set(multifocal.patient_id):
        chosen[case_id] = "Multifocal tumor"
    elif len(multifocal):
        multifocal = multifocal.sort_values(["gt_components", "dice", "patient_id"],
                                            ascending=[False, False, True])
        chosen[multifocal.patient_id.iloc[0]] = "Multifocal tumor"
    if not chosen:
        raise MissingInput("no bilateral or multifocal case found; pass --fig5-cases")
    return chosen


# Figures --------------------------------------------------------------------

def draw_figure1(args, path):
    chosen = ({case_id: "Selected case" for case_id in args.fig1_cases}
              if args.fig1_cases else select_input_cases(args))
    cases = load_cases(args, list(chosen))
    for case in cases:
        case["label"] = chosen[case["id"]]
    return figures.figure1_input_physics(cases, path)


def draw_figure2(args, path):
    return figures.figure2_pipeline_overview(path)


def draw_figure3(args, path):
    scored = [*INPUT_RUNS, *BACKBONE_RUNS, CONTEXT_RUN, *VARIANT_RUNS.values()]
    plotted = [*INPUT_RUNS, *BACKBONE_RUNS]
    require([args.outputs_dir / run / "run_summary.json" for run in dict.fromkeys(scored)]
            + [args.outputs_dir / run / "history.csv" for run in dict.fromkeys(plotted)])
    summaries = {run: json.loads((args.outputs_dir / run / "run_summary.json").read_text(encoding="utf-8"))
                 for run in scored}
    histories = {run: pd.read_csv(args.outputs_dir / run / "history.csv") for run in plotted}
    return figures.figure3_learning_curves(histories, summaries, INPUT_RUNS, BACKBONE_RUNS,
                                           VARIANT_RUNS, "M1_IP3", CONTEXT_RUN, path)


def draw_figure4(args, path):
    processed = f"{args.split}_postprocessed"
    baseline, best = f"{args.baseline_model}_{args.ip}", f"{args.model}_{args.ip}"
    columns = ((baseline, args.baseline_model, args.split),
               (f"{best} raw", args.model, args.split),
               (f"{best} + PP", args.model, processed))
    frames = {name: metrics_with_metadata(args, model, split) for name, model, split in columns}
    chosen = ({case_id: "Selected case" for case_id in args.fig4_cases} if args.fig4_cases
              else select_error_map_cases(frames[columns[-1][0]]))
    cases = load_cases(args, list(chosen))
    for case in cases:
        case.update(label=chosen[case["id"]], predictions={})
        for name, model, split in columns:
            scores = frames[name].set_index("patient_id").loc[case["id"]]
            mask = read_volume(run_folder(args, model, split) / f"{case['id']}_mask.nii.gz",
                               case["mask"].shape)
            case["predictions"][name] = (mask, float(scores.dice), float(scores.hd95_mm))
    return figures.figure4_error_maps(cases, path)


def draw_figure5(args, path):
    chosen = ({case_id: "Selected case" for case_id in args.fig5_cases}
              if args.fig5_cases else select_postprocessing_cases(args))
    cases = load_cases(args, list(chosen))
    metadata = statistics.load_metadata(args.clinical_excel, args.splits_csv).set_index("patient_id")
    # PP2 and PP3 come from the scored pipeline with the parameters locked on validation.
    lock_path = args.postprocessing_dir / "postprocessing_config.json"
    require([lock_path])
    selected = json.loads(lock_path.read_text(encoding="utf-8"))["selected"]
    configs = {"PP2 LCC": {"level": "PP2", "threshold": selected.get("threshold", 0.5)},
               f"{selected['level']} (selected)": selected}
    for case in cases:
        shape = case["mask"].shape
        name = f"{case['id']}_prob.nii.gz"
        probability = read_volume(run_folder(args, args.model, args.fig5_split) / name, shape)
        bilateral = metadata.loc[case["id"], "mri_view"] == "bilateral"
        masks = {"PP0 raw": (probability >= 0.5).astype(np.uint8)}
        for label, config in configs.items():
            masks[label] = postprocess(probability, config, case["spacing"][::-1], bilateral).astype(np.uint8)
        case.update(label=chosen[case["id"]], post1=case["image"][0],
                    probability=probability, masks=masks)
    return figures.figure5_postprocessing(cases, path)


def draw_figure6(args, path):
    raw = metrics_with_metadata(args, args.model, args.split)
    processed = metrics_with_metadata(args, args.model, f"{args.split}_postprocessed")
    statistics.pair_cases(raw, processed)
    return figures.figure6_subgroup_fairness(raw, processed, path)


BUILDERS = dict(zip(NAMES, (draw_figure1, draw_figure2, draw_figure3,
                            draw_figure4, draw_figure5, draw_figure6)))


def generate(args):
    created, skipped = [], {}
    for name, builder in BUILDERS.items():
        if args.only and name.split("_")[0] not in args.only:
            continue
        try:
            created.append(builder(args, args.figures_dir / f"{name}.png"))
            print(f"[OK] {created[-1]}", flush=True)
        except MissingInput as reason:
            skipped[name] = str(reason)
            print(f"[SKIP] {name}: {reason}", flush=True)
    print(f"{len(created)} figure(s) written, {len(skipped)} skipped", flush=True)
    return created, skipped


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default_config.yaml")
    parser.add_argument("--outputs-dir", type=Path, help="Folder holding the 13 runs")
    parser.add_argument("--npz-dir", type=Path, help="Preprocessed full_volume_v1 cases")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "outputs/figures")
    parser.add_argument("--clinical-excel", type=Path)
    parser.add_argument("--splits-csv", type=Path)
    parser.add_argument("--only", nargs="+", choices=[f"fig{i}" for i in range(1, 7)])
    parser.add_argument("--model", choices=["M1", "M2", "M3"], default="M2", help="Best backbone")
    parser.add_argument("--baseline-model", choices=["M1", "M2", "M3"], default="M1")
    parser.add_argument("--ip", choices=["IP1", "IP2", "IP3"], default="IP3")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Figures 4 and 6")
    parser.add_argument("--fig5-split", choices=["val", "test"], default="val")
    parser.add_argument("--fig1-cases", nargs="+")
    parser.add_argument("--fig4-cases", nargs="+")
    parser.add_argument("--fig5-cases", nargs="+")
    parser.add_argument("--postprocessing-dir", type=Path, help="Folder with postprocessing_config.json")
    parser.add_argument("--strict", action="store_true", help="Fail if any figure is skipped")
    args = parser.parse_args(argv)
    paths = load_config(args.config)["paths"]
    for name, key in (("outputs_dir", "outputs_dir"), ("npz_dir", "processed_npz_dir"),
                      ("clinical_excel", "clinical_excel"), ("splits_csv", "splits_metadata_csv")):
        setattr(args, name, getattr(args, name) or Path(paths[key]))
    args.postprocessing_dir = args.postprocessing_dir or args.outputs_dir.parent / "postprocessing"
    return args


def main(argv=None):
    args = parse_args(argv)
    _, skipped = generate(args)
    if args.strict and skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
