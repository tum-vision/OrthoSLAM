#!/usr/bin/env python3
"""Fuse VINS-Mono relative motion and map-derived position observations."""

import argparse
from pathlib import Path

import numpy as np

from orthoslam.input import Scene, load_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    stages = parser.add_mutually_exclusive_group(required=True)
    stages.add_argument("--prepare-vins", action="store_true")
    stages.add_argument(
        "--capture", type=Path, help="Output from the VINS-Mono replay driver"
    )
    parser.add_argument("--dataset", choices=("UAVScenes", "MovingDrone", "MultiFly"))
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument(
        "--heading-stream", type=Path, help="Override the prepared heading NPZ"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scene = Scene(args.scene)
    if args.prepare_vins:
        from baselines.mao.vins_mono.prepare import prepare

        if args.dataset is None:
            parser.error("VINS preparation requires --dataset")
        start = int(scene.stream.frames[0]) if args.start is None else args.start
        end = int(scene.stream.frames[-1]) + 1 if args.end is None else args.end
        if not scene.stream.frames[0] <= start < end <= scene.stream.frames[-1] + 1:
            parser.error("The requested frames are outside the sensor stream")
        prepare(scene, args.dataset, range(start, end), args.output)
        return
    from baselines.mao.vins_mono.map_fusion import map_fusion

    samples = load_arrays(args.heading_stream or args.scene / "mao_heading.npz")
    heading = dict(zip(samples["frames"], samples["heading_rad"]))
    result = map_fusion(scene, args.capture, heading.__getitem__)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "trajectory.npz", **result)


if __name__ == "__main__":
    main()
