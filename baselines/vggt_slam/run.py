"""Run and georeference the vggt slam reconstruction."""

import os
from pathlib import Path
import subprocess

from baselines.colmap.sfm import export_images
from baselines.shared.align import camera_reference
from baselines.shared.dop import align_render
from orthoslam.input import load_arrays
from orthoslam.matching import RomaTurbo
from baselines.shared.baseline import main


def align_vggt(args, scene, views):
    inputs = args.output / "images"
    export_images(scene, views["requested"], inputs)
    working = args.output / "vggt"
    subprocess.run(
        [
            args.python,
            str(Path(__file__).with_name("native_run.py")),
            str(inputs),
            "--checkout",
            str(args.checkout),
            "--checkpoint",
            str(args.checkpoint),
            "--output",
            str(working),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])},
    )
    trajectory = load_arrays(working / "local.npz")
    cloud = load_arrays(working / "cloud.npz")
    prior, elevation = camera_reference(scene, trajectory["frames"][0], args.dataset)
    images = scene.images(kind="any")
    try:
        fit, matches = align_render(
            trajectory,
            cloud,
            trajectory["image_size"],
            images,
            prior,
            elevation,
            RomaTurbo(),
        )
    finally:
        images.close()
    return trajectory, cloud, elevation, fit, matches


if __name__ == "__main__":
    main("vggt", align_vggt)
