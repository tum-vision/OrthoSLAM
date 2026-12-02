#!/usr/bin/env python3
"""Run Kume et al. bundle adjustment with SIFT or FlexGlue."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.kume.bundle import RegistrationFailure, optimize, prepare
from orthoslam.input import Scene, load_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("sfm", type=Path, help="Calibrated COLMAP workspace")
    parser.add_argument(
        "--controls", type=Path, help="Override the prepared noisy XYZ and up vectors"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--matcher", choices=("sift", "flexglue"), default="sift")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trials", type=int, default=100)
    args = parser.parse_args()

    import pycolmap

    scene = Scene(args.scene)
    images = scene.images(kind="any")
    try:
        data = prepare(
            pycolmap.Reconstruction(args.sfm / "model"),
            args.sfm / "images",
            images,
            load_arrays(args.controls or args.scene / "kume_controls.npz"),
            args.matcher,
        )
    finally:
        images.close()
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "problem.npz", **data)
    try:
        result = optimize(data, trials=args.trials, threads=args.threads)
        status = {"registered": True}
    except RegistrationFailure as exc:
        result = dict(
            frames=np.empty(0, dtype=int), C=np.empty((0, 3)), R=np.empty((0, 3, 3))
        )
        status = {"registered": False, "reason": str(exc)}
    (args.output / "registration.json").write_text(json.dumps(status, indent=2) + "\n")
    np.savez_compressed(args.output / "trajectory.npz", **result)


if __name__ == "__main__":
    main()
