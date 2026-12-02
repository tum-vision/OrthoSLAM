#!/usr/bin/env python3
"""Run a localization, ablation, or timing configuration on the benchmark."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from orthoslam.evaluation import aggregate, score
from orthoslam.input import Scene, load_arrays, load_prior, load_surface
from orthoslam.pose_estimator import RunOptions, run, save_run
from orthoslam.visualization import export_visualizations


SETTINGS = {
    "localization": {},
    "dsm": {},
    "no-altitude": {"altitude_sigma": 0.0},
    "no-imu": {"use_imu": False},
    "no-sensors": {"altitude_sigma": 0.0, "use_imu": False},
    "landmarks-only": {"map_constraints": "landmarks"},
    "pose-only": {"map_constraints": "pose"},
    "map-at-start": {"map_constraints": "startup"},
    "sync": {},
    "async": {"mode": "async"},
}


def run_flight(args, case):
    root = args.data / case["dataset"] / "scenes" / case["scene"]
    spec = json.loads((root / "benchmark.json").read_text())
    scene = Scene(root)
    options = replace(
        RunOptions(altitude_sigma=case["altitude_sigma"]), **SETTINGS[args.experiment]
    )
    options = replace(options, initial_tilt_deg=args.initial_tilt, imu_axes_deg=args.imu_axes)
    start, end = case["start"], case["end"]
    if args.limit:
        end = min(end, start + args.limit)
    initial = load_arrays(root / "initialization.npz")
    prior = load_prior(root / "prior.json")
    images = scene.images()
    match_images = None
    try:
        if args.dop_year is not None:
            match_images = scene.images(kind="any", year=args.dop_year)
        if args.dop_gsd is not None:
            from datasets.prepare_map import resample_dop

            match_images = match_images or scene.images()
            source = getattr(match_images, "source", match_images)
            source.dop, source.gsd = resample_dop(source.dop, source.gsd, args.dop_gsd)
        surface = None
        if args.experiment == "dsm":
            condition = (
                None
                if args.dsm_condition == "clean"
                else dict(mode=args.dsm_condition, level=args.dsm_level, seed=0)
            )
            surface = load_surface(root / "dsm.npz", condition)
        cache = None if (args.fresh_start or args.experiment == "dsm") else initial
        result, timing = run(
            images,
            scene.K,
            scene.size,
            scene.stream,
            range(start, end),
            prior,
            options,
            cache=cache,
            initial_tilt=np.asarray(spec["initial_tilt"])
            if spec["initial_tilt"] is not None
            else None,
            surface=surface,
            elevation=spec["offset"][2],
            match_images=match_images,
            checkpoint=args.checkpoint,
        )
        output = args.output / case["dataset"] / case["scene"]
        save_run(output, result, timing)
        if args.visualize:
            export_visualizations(output, images, result, scene.K, scene.size)
    finally:
        if match_images is not None:
            match_images.close()
        images.close()
    if args.no_score:
        return None
    reference = load_arrays(root / "reference.npz")
    scores = {
        stream: score(result, reference, start, end, stream, spec["offset"])
        for stream in ("causal", "final")
    }
    if not args.limit and args.experiment in ("localization", "dsm"):
        expected = case["expected"].get(args.experiment, {})
        for stream, published in expected.items():
            row = scores[stream]
            row["difference_from_paper"] = {
                key: row[key] - value
                for key, value in published.items()
                if value is not None and row.get(key) is not None
            }
    (output / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(f"{case['dataset']}/{case['scene']}: {json.dumps(scores['causal'])}", flush=True)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=SETTINGS)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local FlexGlue checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--scene")
    parser.add_argument("--limit", type=int, help="Use a prefix for a smoke test")
    parser.add_argument("--fresh-start", action="store_true")
    parser.add_argument("--no-score", action="store_true", help="Export poses and timing without evaluation")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--dop-year", type=int)
    parser.add_argument("--dop-gsd", type=float)
    parser.add_argument(
        "--dsm-condition", choices=("clean", "shift", "noise", "patch"), default="clean"
    )
    parser.add_argument("--dsm-level", type=float, default=0.0)
    parser.add_argument("--initial-tilt", type=float, default=0.0)
    parser.add_argument("--imu-axes", type=float, default=0.0)
    args = parser.parse_args()
    if args.dsm_condition != "clean" and args.experiment != "dsm":
        parser.error("Choose dsm to apply a DSM perturbation")
    if (args.dop_year or args.dop_gsd) and (args.fresh_start or args.experiment == "dsm"):
        parser.error("Use the shared first-frame initialization for DOP interventions")
    cohort_file = Path(__file__).resolve().parents[2] / "configs" / "flights.json"
    cohorts = {}
    for case in json.loads(cohort_file.read_text()):
        if args.dataset and case["dataset"] != args.dataset:
            continue
        if args.scene and case["scene"] != args.scene:
            continue
        scores = run_flight(args, case)
        cohorts.setdefault(case["dataset"], []).append(scores)
    if not cohorts:
        parser.error("No matching flights")
    if args.no_score:
        return
    report = {
        dataset: {s: aggregate([r[s] for r in results]) for s in ("causal", "final")}
        for dataset, results in cohorts.items()
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
