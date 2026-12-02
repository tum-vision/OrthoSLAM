#!/usr/bin/env python3
"""Reproduce the supplementary runtime comparisons on MovingDrone."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
PROFILES = {"4-100": (4, 100), "4-25": (4, 25), "4-10": (4, 10), "2-100": (2, 100)}
PAPER_METHODS = {
    "orthoslam-dsm": "OrthoSLAM (causal)",
    "orthotrack": "OrthoTrack",
    "droid-slam": "DROID-SLAM",
    "dpvo": "DPVO",
}


def physical_cores(count):
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple(
            (topology / name).read_text() for name in ("physical_package_id", "core_id")
        )
        cores.setdefault(key, cpu)
    if len(cores) < count:
        raise ValueError(
            f"Need {count} physical CPU cores in the current affinity mask"
        )
    return list(cores.values())[:count]


def read_timing(path, count, frame_key):
    data = json.loads(path.read_text())
    if data[frame_key] != count:
        raise ValueError(f"{path}: expected {count} frames, got {data[frame_key]}")
    return data


def run_method(args, flight, method, folder, cpus, env, *, anchors=None):
    name, start, end = flight
    count = end - start
    scene = args.data / "MovingDrone/scenes" / name
    if method.startswith("orthoslam"):
        mode = "dsm" if method == "orthoslam-dsm" else "localization"
        command = [
            sys.executable,
            Path(__file__).with_name("run.py"),
            mode,
            "--data",
            args.data,
            "--dataset",
            "MovingDrone",
            "--scene",
            name,
            "--output",
            folder,
            "--limit",
            count,
            "--fresh-start",
            "--no-score",
        ]
        trajectory = folder / "MovingDrone" / name
    elif method in ("orthotrack", "turbo-anchors"):
        fine, coarse = (
            ("precise", "base") if method == "orthotrack" else ("turbo", "turbo")
        )
        command = [
            sys.executable,
            "-m",
            "baselines.orthotrack.run",
            scene,
            "--prepared",
            "--checkout",
            args.orthotrack,
            "--python",
            args.orthotrack_python,
            "--fine-matcher",
            fine,
            "--coarse-matcher",
            coarse,
            "--start",
            start,
            "--end",
            end,
            "--output",
            folder,
        ]
        trajectory = folder
    else:
        module = "droid_slam" if method == "droid-slam" else "dpvo"
        command = [
            getattr(args, f"{module}_python"),
            "-m",
            f"baselines.{module}.run",
            scene,
            "--checkout",
            getattr(args, module),
            "--checkpoint",
            getattr(args, f"{module}_checkpoint"),
            "--anchors",
            anchors / "anchors.npz",
            "--start",
            start,
            "--end",
            end,
            "--output",
            folder,
        ]
        trajectory = folder

    folder.mkdir(parents=True)
    pin = ["taskset", "-c", ",".join(map(str, cpus))]
    with (folder / "run.log").open("w") as log:
        started = perf_counter()
        done = subprocess.run(
            pin + list(map(str, command)), stdout=log, stderr=subprocess.STDOUT, env=env
        )
        process_s = perf_counter() - started
    if done.returncode:
        raise RuntimeError(
            f"{method} on {name} exited with {done.returncode}. See {folder / 'run.log'}"
        )

    path = trajectory / "timing.json"
    if method in ("orthotrack", "turbo-anchors"):
        timing = read_timing(path, count, "frames_processed")
        return {
            "wall_s": timing["wall_s"],
            "keyframe_service_s": timing["keyframe_service_s"],
            "successful_keyframes": timing["successful_keyframes"],
        }
    timing = read_timing(path, count, "frames_requested")
    if not (trajectory / "trajectory.npz").is_file() or not timing["poses"]:
        raise ValueError(f"No poses exported by {method} on {name}")
    if method.startswith("orthoslam"):
        return {"wall_s": process_s}
    return {key: timing[key] for key in ("odometry_s", "segment_alignment_s")}


def effective_sms(env):
    command = (
        "import torch; assert torch.cuda.device_count() == 1; "
        "torch.ones(1, device='cuda'); torch.cuda.synchronize(); "
        "print(torch.cuda.get_device_properties(0).multi_processor_count)"
    )
    return int(
        subprocess.check_output([sys.executable, "-c", command], text=True, env=env)
    )


def resources(args, flight, env):
    if not os.environ.get("CUDA_MPS_PIPE_DIRECTORY"):
        raise ValueError(
            "Start or connect to an MPS server and set CUDA_MPS_PIPE_DIRECTORY"
        )
    full_sms = effective_sms(dict(env, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="100"))
    frame_count = flight[2] - flight[1]
    results = []
    for profile in args.profile or PROFILES:
        count, share = PROFILES[profile]
        cpus = physical_cores(count)
        limited = dict(env, CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=str(share))
        sms = full_sms if share == 100 else effective_sms(limited)
        if share < 100 and not 0 < sms < full_sms:
            raise ValueError(f"MPS did not reduce the effective SM count at {share}%")
        print(f"{profile}: CPUs {cpus}, {sms}/{full_sms} GPU SMs", flush=True)
        for method in ("orthotrack", "orthoslam", "orthoslam-dsm"):
            folder = args.output / profile / method
            run_method(args, flight, method, folder / "warmup", cpus, limited)
            times = [
                run_method(
                    args, flight, method, folder / f"run-{i + 1}", cpus, limited
                )["wall_s"]
                for i in range(args.repeats)
            ]
            results.append(
                {
                    "profile": profile,
                    "cpus": cpus,
                    "mps_percent": share,
                    "effective_sms": sms,
                    "method": method,
                    "frames": frame_count,
                    "wall_s": times,
                    "median_frames_s": median(
                        frame_count / elapsed for elapsed in times
                    ),
                }
            )
    return {"scene": flight[0], "runs": results}


def compare(args, flights, env):
    cpus = physical_cores(4)
    runs = []
    for flight in flights:
        name, start, end = flight
        print(f"Timing {name}, frames {start}–{end - 1}", flush=True)
        folder = args.output / name
        anchors = folder / "turbo-anchors"
        turbo = run_method(args, flight, "turbo-anchors", anchors, cpus, env)
        service_s = turbo["keyframe_service_s"]
        if (
            turbo["successful_keyframes"] < 2
            or not math.isfinite(service_s)
            or service_s <= 0
        ):
            raise ValueError(f"{name}: expected at least two timed map keyframes")
        for method in PAPER_METHODS:
            timing = run_method(
                args, flight, method, folder / method, cpus, env, anchors=anchors
            )
            if method in ("droid-slam", "dpvo"):
                timing["keyframe_service_s"] = service_s
                timing["wall_s"] = (
                    timing["odometry_s"] + service_s + timing["segment_alignment_s"]
                )
            runs.append(
                {
                    "scene": name,
                    "method": method,
                    "frames": end - start,
                    "frames_s": (end - start) / timing["wall_s"],
                    **timing,
                }
            )

    with (ROOT / "outputs/paper/localization.csv").open() as file:
        paper = {
            row["method"]: row
            for row in csv.DictReader(file)
            if row["dataset"] == "MovingDrone" and row["condition"] == "With a DSM"
        }
    methods = {
        method: {
            "mean_frames_s": mean(
                row["frames_s"] for row in runs if row["method"] == method
            ),
            "table_3_r_at_5_percent": float(paper[label]["r_at_5_percent"]),
            "table_3_xy_m": float(paper[label]["xy_m"]),
        }
        for method, label in PAPER_METHODS.items()
    }
    return {"cpus": cpus, "flights": len(flights), "methods": methods, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("resources", "compare"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--orthotrack", type=Path, required=True)
    parser.add_argument("--orthotrack-python", default=sys.executable)
    parser.add_argument("--droid-slam", type=Path)
    parser.add_argument("--droid-slam-python", default=sys.executable)
    parser.add_argument("--droid-slam-checkpoint", type=Path)
    parser.add_argument("--dpvo", type=Path)
    parser.add_argument("--dpvo-python", default=sys.executable)
    parser.add_argument("--dpvo-checkpoint", type=Path)
    parser.add_argument("--scene", help="Select one flight for the method comparison")
    parser.add_argument("--limit", type=int, help="Use a prefix for a smoke test")
    parser.add_argument(
        "--profile", choices=PROFILES, action="append", help="Select a resource profile"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="Measured runs per resource profile"
    )
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--repeats and --limit must be positive")
    if args.study == "resources" and args.scene is not None:
        parser.error("The resource study uses estrel")
    if args.study == "compare" and not all(
        (args.droid_slam, args.droid_slam_checkpoint, args.dpvo, args.dpvo_checkpoint)
    ):
        parser.error(
            "The method comparison requires DROID-SLAM and DPVO checkouts and checkpoints"
        )
    scene = "estrel" if args.study == "resources" else args.scene
    flights = [
        (
            row["scene"],
            row["start"],
            min(row["end"], row["start"] + args.limit) if args.limit else row["end"],
        )
        for row in json.loads((ROOT / "configs/flights.json").read_text())
        if row["dataset"] == "MovingDrone" and (scene is None or row["scene"] == scene)
    ]
    if not flights:
        parser.error("No matching MovingDrone flights")
    args.output.mkdir(parents=True)
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1"
    )
    result = (
        resources(args, flights[0], env)
        if args.study == "resources"
        else compare(args, flights, env)
    )
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
