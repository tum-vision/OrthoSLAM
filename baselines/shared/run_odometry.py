#!/usr/bin/env python3
"""Run DROID-SLAM or DPVO with optional two-anchor segment alignment."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from baselines.shared.align import align_segments
from baselines.shared.visual_odometry import run_local
from orthoslam.input import Scene, load_arrays


def main(method):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    anchor_source = parser.add_mutually_exclusive_group()
    anchor_source.add_argument(
        "--anchors", type=Path, help="Previously generated map keyframes NPZ"
    )
    anchor_source.add_argument(
        "--orthotrack", type=Path, help="Generate Turbo map anchors with this checkout"
    )
    parser.add_argument("--orthotrack-python", default=sys.executable)
    parser.add_argument("--anchor-stride", type=int, default=1)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--buffer", type=int, default=1024)
    args = parser.parse_args()
    if args.start >= args.end:
        parser.error("The requested frame range is empty")
    anchors_path = args.anchors
    anchor_s = None
    if args.orthotrack:
        folder = args.output / "map_anchors"
        begin = perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "baselines.orthotrack.run",
                str(args.scene),
                "--prepared",
                "--checkout",
                str(args.orthotrack),
                "--python",
                args.orthotrack_python,
                "--fine-matcher",
                "turbo",
                "--stride",
                str(args.anchor_stride),
                "--start",
                str(args.start),
                "--end",
                str(args.end),
                "--output",
                str(folder),
            ],
            check=True,
        )
        anchor_s = perf_counter() - begin
        anchors_path = folder / "anchors.npz"
    scene = Scene(args.scene)
    start = perf_counter()
    result = run_local(
        method,
        scene,
        range(args.start, args.end),
        args.checkout,
        args.checkpoint,
        args.buffer,
    )
    elapsed = perf_counter() - start
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "local.npz", **result)
    alignment_s = 0.0
    if anchors_path:
        begin = perf_counter()
        anchors = load_arrays(anchors_path)
        map_poses = {
            int(f): (C, R)
            for f, C, R in zip(anchors["frames"], anchors["C"], anchors["R"])
        }
        result["C"], result["R"] = align_segments(
            result["frames"], result["C"], result["R"], map_poses
        )
        alignment_s = perf_counter() - begin
        np.savez_compressed(output / "trajectory.npz", **result)
    (output / "timing.json").write_text(
        json.dumps(
            {
                "odometry_s": elapsed,
                "segment_alignment_s": alignment_s,
                "precomputed_anchors": bool(args.anchors),
                "anchor_generation_wall_s": anchor_s,
                "frames_requested": args.end - args.start,
                "poses": len(result["frames"]),
            },
            indent=2,
        )
        + "\n"
    )
