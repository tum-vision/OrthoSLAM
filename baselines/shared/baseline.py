"""Shared command-line options and outputs for reconstruction-based baselines."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from orthoslam.input import Scene


def main(method, run):
    parser = argparse.ArgumentParser(description=__doc__)
    if method == "colmap":
        parser.add_argument(
            "--registration", choices=("dop", "larsson", "gcp"), default="dop"
        )
    parser.add_argument("scene", type=Path)
    parser.add_argument(
        "--dataset", required=True, choices=("MovingDrone", "UAVScenes", "MultiFly")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--views", type=Path, help="Override the reconstruction view list"
    )
    parser.add_argument(
        "--sfm", type=Path, help="Reuse an output from reconstruction.py"
    )
    parser.add_argument("--vocabulary", type=Path)
    parser.add_argument("--checkout", type=Path, help="VGGT-SLAM or VidMap checkout")
    parser.add_argument("--checkpoint", type=Path, help="VGGT or FlexGlue weights")
    parser.add_argument(
        "--python", default=sys.executable, help="Python for the upstream environment"
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cpu", action="store_true", help="Use CPU for COLMAP SfM")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.method = method
    if method == "colmap" and args.registration != "dop":
        args.method = f"colmap-{args.registration}"
    if args.method in ("vggt", "vidmap") and args.checkout is None:
        parser.error("Supply --checkout for the upstream method")
    if args.method == "vggt" and args.checkpoint is None:
        parser.error("Supply the VGGT --checkpoint")

    import torch

    np.random.seed(0)
    cv2.setRNGSeed(0)
    torch.manual_seed(0)
    scene = Scene(args.scene)
    views = json.loads((args.views or args.scene / "reconstruction.json").read_text())
    if args.method == "vidmap":
        views.setdefault("start", int(scene.stream.frames[0]))
        views.setdefault("end", int(scene.stream.frames[-1]) + 1)
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory, cloud, elevation, fit, matches = run(args, scene, views)
    scale, rotation, shift = fit
    centers = trajectory["C"]
    if len(shift) == 2:
        shift = np.r_[shift, elevation - scale * rotation[2] @ centers[0]]
    np.savez_compressed(
        args.output / "trajectory.npz",
        frames=trajectory["frames"],
        C=scale * centers @ rotation.T + shift,
        R=rotation @ trajectory["R"],
    )
    np.savez_compressed(args.output / "dop_matches.npz", **matches)
    if cloud is not None:
        np.savez_compressed(
            args.output / "aligned_cloud.npz",
            xyz=scale * cloud["xyz"] @ rotation.T + shift,
            rgb=cloud["rgb"],
        )
    (args.output / "registration.json").write_text(
        json.dumps(
            dict(
                method=args.method,
                poses=len(centers),
                scale=float(scale),
                rotation=rotation.tolist(),
                shift=shift.tolist(),
            ),
            indent=2,
        )
        + "\n"
    )
