#!/usr/bin/env python3
"""Run calibrated SfM or densify a fixed trajectory on the benchmark views."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.colmap.sfm import cameras, extract, reconstruct
from orthoslam.input import Scene, load_arrays
from orthoslam.reconstruction import densify, triangulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=Path, help="JSON with requested and mvs_views frame lists")
    parser.add_argument("--vocabulary", type=Path)
    parser.add_argument("--sfm", type=Path, help="Reuse a previously extracted COLMAP workspace")
    parser.add_argument("--trajectory", type=Path, help="Fixed poses for OrthoSLAM + MVS")
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()
    if args.trajectory and not args.dense:
        parser.error("Use --dense with a fixed trajectory")
    scene = Scene(args.scene)
    views = json.loads((args.views or args.scene / "reconstruction.json").read_text())
    if args.sfm:
        database, images = args.sfm / "database.db", args.sfm / "images"
    else:
        database, images = extract(
            scene, views["requested"], args.output, args.vocabulary, args.cpu
        )
    if args.trajectory:
        trajectory = load_arrays(args.trajectory)
        trajectory["C"] += args.offset
        model, model_dir = triangulate(trajectory, database, images, args.output / "fixed")
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        model, model_dir = reconstruct(database, images, args.output)
        np.savez_compressed(args.output / "local.npz", **cameras(model))
    if args.dense:
        densify(model, model_dir, images, views["mvs_views"], args.output / "dense", args.gpu)


if __name__ == "__main__":
    main()
