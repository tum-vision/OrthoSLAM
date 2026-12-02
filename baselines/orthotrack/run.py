#!/usr/bin/env python3
"""Run the upstream OrthoTrack tracker and export successful map keyframes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from orthoslam.input import Scene, load_arrays


def prepared_inputs(path, output):
    """Expose the prepared map grid and camera calibration to OrthoTrack."""
    import rasterio
    from rasterio.transform import from_origin

    metadata = json.loads((path / "meta.json").read_text())
    inputs = output / "inputs"
    inputs.mkdir(exist_ok=True)
    scene = Scene(path)
    images = scene.images(kind="any")
    try:
        with rasterio.open(
            inputs / "dop.tif",
            "w",
            driver="GTiff",
            width=images.dop.shape[1],
            height=images.dop.shape[0],
            count=3,
            dtype="uint8",
            transform=from_origin(images.left, images.top, images.gsd, images.gsd),
        ) as file:
            file.write(np.moveaxis(images.dop, -1, 0))
    finally:
        images.close()
    surface = load_arrays(path / "dsm.npz")
    height = surface["height"].astype(np.float32)
    left, _, _, top = surface["bounds"]
    spacing = float(surface["gsd"])
    with rasterio.open(
        inputs / "dsm.tif",
        "w",
        driver="GTiff",
        width=height.shape[1],
        height=height.shape[0],
        count=1,
        dtype="float32",
        nodata=np.nan,
        transform=from_origin(left, top, spacing, spacing),
    ) as file:
        file.write(height, 1)

    intrinsics = json.loads((path / "intrinsics.json").read_text())
    if scene.calibration.is_file():
        calibration = json.loads(scene.calibration.read_text())
        k = np.asarray(calibration["raw_K"])
        intrinsics.update(
            fx=k[0, 0],
            fy=k[1, 1],
            cx=k[0, 2],
            cy=k[1, 2],
            dist_coef=calibration["raw_distortion"],
        )
    (inputs / "intrinsics.json").write_text(json.dumps(intrinsics))
    footage = path / "video.mp4" if (path / "video.mp4").is_file() else path / "images"
    return [
        "--footage",
        str(footage),
        "--dop",
        str(inputs / "dop.tif"),
        "--dsm",
        str(inputs / "dsm.tif"),
        "--intrinsics",
        str(inputs / "intrinsics.json"),
        "--fps",
        str(metadata["frame_rate"]),
    ]


def convert(inputs, directory):
    indices, centers, rotations = [], [], []
    keyframes = []
    for row in inputs:
        if row.get("success") not in (True, "True"):
            continue
        xyz = [row.get(f"est_{name}") for name in "xyz"]
        quaternion = [row.get(f"est_{name}") for name in ("qx", "qy", "qz", "qw")]
        if any(value is None for value in xyz + quaternion):
            continue
        indices.append(int(row["frame_id"]))
        centers.append(xyz)
        rotations.append(Rotation.from_quat(quaternion).as_matrix())
        keyframes.append(row.get("is_keyframe") in (True, "True"))
    poses = dict(
        frames=np.array(indices, dtype=int),
        C=np.array(centers).reshape(-1, 3),
        R=np.array(rotations).reshape(-1, 3, 3),
    )
    valid = np.array(keyframes, dtype=bool)
    np.savez_compressed(directory / "trajectory.npz", **poses)
    np.savez_compressed(
        directory / "anchors.npz", **{k: v[valid] for k, v in poses.items()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fine-matcher", default="precise", choices=("precise", "turbo")
    )
    parser.add_argument("--coarse-matcher", choices=("base", "turbo"))
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--min-agl", type=float, help="Minimum matching height in meters"
    )
    parser.add_argument(
        "--python", default=sys.executable, help="OrthoTrack environment Python"
    )
    parser.add_argument(
        "--prepared", action="store_true", help="Read a prepared OrthoSLAM scene"
    )
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    root, output = args.checkout.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = args.scene.resolve()
    inputs = (
        prepared_inputs(scene, output)
        if args.prepared
        else ["--sequence_dir", str(scene)]
    )
    fine = args.fine_matcher
    coarse = args.coarse_matcher or ("turbo" if fine == "turbo" else "base")
    min_agl = args.min_agl
    if min_agl is None:
        min_agl = 0.0 if scene.parent.parent.name == "MultiFly" else 50.0
    started = perf_counter()
    subprocess.run(
        [
            args.python,
            "scripts/run_tracking.py",
            *inputs,
            "--fine_matcher",
            fine,
            "--coarse_matcher",
            coarse,
            "--skip_frames",
            str(args.stride),
            "--min_matching_agl",
            str(min_agl),
            "--output",
            str(output),
            "--start_frame",
            str(args.start),
            "--end_frame",
            str(args.end),
        ],
        check=True,
        cwd=root,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join(
                (str(root), str(root / "thirdparty/RoMaV2/src"))
            ),
        },
    )
    elapsed = perf_counter() - started
    files = list(output.glob("**/results.json"))
    if len(files) != 1:
        raise FileNotFoundError("Could not identify OrthoTrack results.json")
    frames = json.loads(files[0].read_text())["frames"]
    convert(frames, output)
    keyframe_times = [
        row["processing_time"]
        for row in frames
        if row.get("is_keyframe") in (True, "True") and row.get("success") in (True, "True")
    ]
    timing = {
        "wall_s": elapsed,
        "frames_processed": len(frames),
        "successful_keyframes": len(keyframe_times),
        "keyframe_service_s": sum(keyframe_times),
    }
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")


if __name__ == "__main__":
    main()
