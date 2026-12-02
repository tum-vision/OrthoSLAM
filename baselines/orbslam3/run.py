#!/usr/bin/env python3
"""Run monocular-inertial ORB-SLAM3 on a calibrated sequence."""

import argparse
import json
from pathlib import Path

import numpy as np

from baselines.orbslam3.registration import register
from baselines.orbslam3.stream import run
from orthoslam.input import Scene, load_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--start", type=int, required=True, help="First scored frame")
    parser.add_argument(
        "--dataset",
        choices=("UAVScenes", "MovingDrone", "MultiFly"),
        help="Override the prepared scene dataset name",
    )
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--scale", type=float, help="Override the benchmark image scale"
    )
    parser.add_argument(
        "--time-offset",
        type=float,
        help="Override the benchmark camera-to-IMU time correction in seconds",
    )
    parser.add_argument(
        "--map", action="store_true", help="Place the first tracked pose using the DOP"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="FlexGlue checkpoint for map alignment"
    )
    args = parser.parse_args()
    dataset = args.dataset or args.scene.absolute().parent.parent.name
    scale = args.scale
    if scale is None:
        scale = 0.5 if dataset in ("UAVScenes", "MultiFly") else 1.0
    if not 0 < scale <= 1:
        parser.error("Set an image scale in (0, 1]")

    scene = Scene(args.scene)
    if (
        not scene.stream.frames[0]
        <= args.start
        < args.end
        <= scene.stream.frames[-1] + 1
    ):
        parser.error("Set a nonempty frame interval within the sensor stream")
    time_offset = args.time_offset
    if time_offset is None and dataset == "UAVScenes":
        path = (
            Path(__file__).resolve().parents[2] / "configs/orbslam3_camera_offsets.json"
        )
        time_offset = json.loads(path.read_text()).get(args.scene.name)
        if time_offset is None:
            parser.error(
                "Set --time-offset for a UAVScenes flight outside the benchmark"
            )
    if time_offset:
        scene.stream.shift_camera_times(time_offset)
    frame_rate = {"MovingDrone": 30, "UAVScenes": 10, "MultiFly": 10}.get(dataset)
    if frame_rate is None:
        frame_rate = round(1 / np.median(np.diff(scene.stream.camera_times)))
    # MultiFly tracking starts at frame zero, before the scoring interval.
    tracking_start = (
        int(scene.stream.frames[0]) if dataset == "MultiFly" else args.start
    )
    run(
        scene,
        range(tracking_start, args.end),
        args.binary,
        args.vocabulary,
        args.output,
        scale,
        frame_rate,
    )
    if args.map:
        trajectory, registration = register(
            scene,
            dataset,
            args.start,
            load_arrays(args.output / "local.npz"),
            args.checkpoint,
        )
        np.savez_compressed(args.output / "trajectory.npz", **trajectory)
        (args.output / "registration.json").write_text(
            json.dumps(registration, indent=2) + "\n"
        )
        print(json.dumps(registration))


if __name__ == "__main__":
    main()
