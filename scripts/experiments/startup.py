#!/usr/bin/env python3
"""Localize a flight by first-frame retrieval or delayed VIO startup."""

import argparse
import json
from pathlib import Path
from time import perf_counter


from orthoslam.input import Scene
from orthoslam.pose_estimator import RunOptions, run, save_run
from orthoslam.retrieval.startup import estimate_first_pose, make_localizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--agl-range", type=float, nargs=2)
    parser.add_argument(
        "--strategy", choices=("first-frame", "delayed"), default="first-frame"
    )
    parser.add_argument(
        "--benchmark-inputs",
        action="store_true",
        help="Use the prepared Table 7 inputs",
    )
    parser.add_argument("--checkpoint", type=Path, help="Local FlexGlue checkpoint")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--dop-year", type=int)
    parser.add_argument("--index-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--score", action="store_true", help="Score the requested interval"
    )
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--altitude-sigma", type=float, default=0.5)
    args = parser.parse_args()
    spec = None
    if args.benchmark_inputs:
        if args.strategy != "delayed" or args.dop_year is not None:
            parser.error("Prepared delayed inputs select the map and startup strategy")
        spec = json.loads((args.scene / "startup.json").read_text())
    agl_range = args.agl_range or (spec["agl_range"] if spec else None)
    if agl_range is None or agl_range[0] <= 0 or agl_range[1] <= agl_range[0]:
        parser.error("Supply an increasing, positive AGL range")
    if not args.index_only and args.output is None:
        parser.error("Provide an output folder to run the flight")

    def save(result, timing):
        save_run(args.output, result, timing)
        if args.score:
            from orthoslam.evaluation import initialization_score, score
            from orthoslam.input import load_arrays

            offset = json.loads((args.scene / "benchmark.json").read_text())["offset"]
            if spec is not None:
                offset[:2] = spec["reference_xy_offset"]
            reference = load_arrays(args.scene / "reference.npz")
            metrics = score(result, reference, start, end, offset=offset)
            metrics.update(
                initialization_score(
                    result, reference, start, end, scene.stream.time, offset
                )
            )
            (args.output / "scores.json").write_text(
                json.dumps(metrics, indent=2) + "\n"
            )
            print(json.dumps(metrics))

    scene = Scene(
        args.scene, sensor_path=args.scene / "startup_sensors.npz" if spec else None
    )
    images = scene.images(kind="any", year=args.dop_year, include_map=spec is None)
    try:
        if spec:
            images.load_orthophoto(
                args.scene / spec["map"],
                spec["bounds"],
                spec["gsd"],
                sha256=spec["map_sha256"],
            )
        start = args.start
        if start is None:
            start = spec["start"] if spec else int(scene.stream.frames[0])
        end = args.end
        if end is None:
            end = spec["end"] if spec else int(scene.stream.frames[-1]) + 1
        if not scene.stream.frames[0] <= start < end <= scene.stream.frames[-1] + 1:
            parser.error("The requested frame interval is outside the sensor stream")
        localizer = make_localizer(images, scene.K, scene.size, agl_range, args.index)
        begin = perf_counter()
        localizer.build()
        print(json.dumps({"index_s": perf_counter() - begin}), flush=True)
        if args.index_only:
            return
        if args.strategy == "delayed":
            from orthoslam.retrieval.delayed import run_delayed

            result, timing = run_delayed(
                scene,
                images,
                localizer,
                range(start, end),
                args.altitude_sigma,
                args.checkpoint,
            )
            save(result, timing)
            print(
                json.dumps(
                    {k: timing[k] for k in ("aligned", "first_map_pose", "poses")}
                )
            )
            return
        cache = estimate_first_pose(
            localizer, images, scene.K, scene.size, images.frame(start)
        )
        result, timing = run(
            images,
            scene.K,
            scene.size,
            scene.stream,
            range(start, end),
            None,
            RunOptions(altitude_sigma=args.altitude_sigma),
            cache=cache,
            checkpoint=args.checkpoint,
        )
        save(result, timing)
    finally:
        images.close()


if __name__ == "__main__":
    main()
