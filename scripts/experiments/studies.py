#!/usr/bin/env python3
"""Run the paired ablations or the synchronous/asynchronous timing cohort."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from orthoslam.evaluation import aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", choices=("sensors", "map-constraints", "map-quality", "sensitivity", "runtime")
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--scene")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    flights = json.loads((config_dir / "flights.json").read_text())
    cohorts = json.loads((config_dir / "study_flights.json").read_text())
    studies = {
        "sensors": [
            (name, name, []) for name in ("localization", "no-altitude", "no-imu", "no-sensors")
        ],
        "map-constraints": [
            (name, name, [])
            for name in ("localization", "landmarks-only", "pose-only", "map-at-start")
        ],
        "map-quality": [
            ("native", "localization", []),
            *[(f"year-{year}", "localization", ["--dop-year", str(year)]) for year in (2022, 2016)],
            *[(f"gsd-{gsd}", "localization", ["--dop-gsd", str(gsd)]) for gsd in (0.5, 1.5)],
        ],
        "sensitivity": [
            ("dop", "localization", []),
            ("clean-dsm", "dsm", []),
            *[
                (f"dsm-{kind}-{level}", "dsm", ["--dsm-condition", kind, "--dsm-level", str(level)])
                for kind, level in (("shift", 5), ("noise", 3), ("patch", 15), ("patch", -15))
            ],
            *[
                (f"{cue}-{angle}", "localization", [f"--{cue}", str(angle)])
                for cue in ("initial-tilt", "imu-axes")
                for angle in (-3, -1, 1, 3)
            ],
        ],
        "runtime": [("sync", "sync", []), ("async", "async", [])],
    }
    selected = [
        row
        for row in flights
        if (args.dataset is None or args.dataset == row["dataset"])
        and (args.scene is None or args.scene == row["scene"])
    ]
    if args.study == "sensitivity":
        selected = [
            r for r in selected if r["scene"] in cohorts["sensitivity"].get(r["dataset"], [])
        ]
    if args.study == "runtime":
        selected = [r for r in selected if r["scene"] in cohorts["timing"].get(r["dataset"], [])]
    if args.study == "map-quality":
        selected = [r for r in selected if r["dataset"] == "MultiFly"]
    if not selected:
        parser.error("No flights selected for the requested study")
    runner = Path(__file__).with_name("run.py")
    extra = ["--limit", str(args.limit)] if args.limit else []
    for folder, variant, flags in studies[args.study]:
        for row in selected:
            subprocess.run(
                [
                    sys.executable,
                    str(runner),
                    variant,
                    "--data",
                    str(args.data),
                    "--output",
                    str(args.output / folder),
                    "--dataset",
                    row["dataset"],
                    "--scene",
                    row["scene"],
                    *extra,
                    *flags,
                ],
                check=True,
            )
        cohort_scores = {}
        for row in selected:
            path = args.output / folder / row["dataset"] / row["scene"] / "scores.json"
            cohort_scores.setdefault(row["dataset"], []).append(json.loads(path.read_text()))
        summary = {
            dataset: {
                stream: aggregate([entry[stream] for entry in records])
                for stream in ("causal", "final")
            }
            for dataset, records in cohort_scores.items()
        }
        (args.output / folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
