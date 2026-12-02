#!/usr/bin/env python3
"""Localize and map a calibrated drone video."""

import argparse
import json
from pathlib import Path

import numpy as np

from orthoslam.dji import ALTITUDE_TOPIC, IMU_TOPIC, sensor_stream
from orthoslam.input import (
    Scene,
    VideoScene,
    load_prior,
    load_surface,
    pose_fields,
    prior_from_heading,
    video_info,
)
from orthoslam.pose_estimator import RunOptions, run, save_run
from orthoslam.sensor_stream import SensorStream
from orthoslam.visualization import export_visualizations


def open_scene(args, parser):
    raw_sensors = args.dji_bag or args.imu_csv
    if args.scene:
        if any(
            (
                args.video,
                args.dop,
                args.intrinsics,
                raw_sensors,
                args.dji_srt,
                args.imu_calibration,
                args.camera_times,
                args.video_start_time is not None,
            )
        ):
            parser.error(
                "Use a prepared scene folder or supply the individual video and map files"
            )
        return Scene(
            args.scene, sensor_path=args.sensors, calibration=args.rectification
        ), True
    if not all((args.video, args.dop, args.intrinsics)):
        parser.error("Direct input requires --video, --intrinsics, and --dop")
    if args.sensors:
        if any(
            (
                args.dji_srt,
                args.imu_calibration,
                args.camera_times,
                args.video_start_time is not None,
            )
        ):
            parser.error(
                "A prepared sensor file already supplies its camera clock and calibration"
            )
        stream = SensorStream.load(args.sensors)
        return VideoScene(
            args.video, args.dop, args.intrinsics, stream, args.rectification
        ), True
    if not raw_sensors or not args.imu_calibration:
        parser.error("Supply --sensors or DJI/CSV IMU data with --imu-calibration")
    count, fps, _ = video_info(args.video)
    if args.camera_times:
        rows = np.genfromtxt(args.camera_times, delimiter=",", names=True, ndmin=1)
        if not np.array_equal(rows["frame"], np.arange(count)):
            parser.error(
                "Camera times must have one timestamp for each video frame, starting at zero"
            )
        times = rows["time"]
    elif args.video_start_time is not None:
        times = args.video_start_time + np.arange(count) / fps
    else:
        parser.error("Supply synchronized --camera-times or --video-start-time")
    stream, altitude = sensor_stream(
        times,
        args.imu_calibration,
        bag=args.dji_bag,
        imu_csv=args.imu_csv,
        subtitles=args.dji_srt,
        subtitle_offset=args.subtitle_offset,
        imu_topic=args.imu_topic,
        altitude_topic=args.altitude_topic,
    )
    return VideoScene(
        args.video, args.dop, args.intrinsics, stream, args.rectification
    ), altitude is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, nargs="?", help="Prepared scene directory")
    group = parser.add_argument_group("video and maps")
    group.add_argument("--video", type=Path)
    group.add_argument("--intrinsics", type=Path, help="Pinhole intrinsics JSON")
    group.add_argument(
        "--rectification", type=Path, help="Optional lens rectification JSON"
    )
    group.add_argument("--dop", type=Path, help="North-up RGB orthophoto GeoTIFF")
    group.add_argument(
        "--dsm", type=Path, help="Optional surface-model GeoTIFF or prepared NPZ"
    )
    group.add_argument(
        "--camera-elevation",
        type=float,
        help="Initial elevation in the DSM height reference",
    )

    group = parser.add_argument_group("sensor inputs")
    sensor = group.add_mutually_exclusive_group()
    sensor.add_argument("--sensors", type=Path, help="Prepared sensor NPZ")
    sensor.add_argument("--dji-bag", type=Path, help="DJI Onboard SDK ROS bag with IMU")
    sensor.add_argument(
        "--imu-csv", type=Path, help="Timestamped gyroscope and accelerometer readings"
    )
    group.add_argument(
        "--imu-calibration", type=Path, help="IMU-to-camera calibration JSON"
    )
    clock = group.add_mutually_exclusive_group()
    clock.add_argument(
        "--camera-times", type=Path, help="CSV with frame,time in the sensor clock"
    )
    clock.add_argument(
        "--video-start-time", type=float, help="First frame time in the sensor clock"
    )
    group.add_argument(
        "--dji-srt", type=Path, help="DJI subtitle file with relative altitude"
    )
    group.add_argument(
        "--subtitle-offset",
        type=float,
        default=0,
        help="Seconds into the subtitle timeline where the video starts",
    )
    group.add_argument("--imu-topic", default=IMU_TOPIC)
    group.add_argument("--altitude-topic", default=ALTITUDE_TOPIC)
    group.add_argument("--altitude-sigma", type=float, default=0.5)

    group = parser.add_argument_group("startup")
    startup = group.add_mutually_exclusive_group()
    startup.add_argument(
        "--first-pose",
        type=Path,
        help="Known first frame rotation R, camera center C, and agl in JSON",
    )
    startup.add_argument(
        "--prior", type=Path, help="Coarse start JSON with R, xy, and agl"
    )
    startup.add_argument(
        "--xy", nargs=2, type=float, help="Coarse start east/north in meters"
    )
    startup.add_argument(
        "--agl-range",
        nargs=2,
        type=float,
        help="Height search range in meters for global retrieval",
    )
    group.add_argument(
        "--heading", type=float, help="Camera +x heading in degrees from east"
    )
    group.add_argument(
        "--agl", type=float, help="Approximate height above ground in meters"
    )
    group.add_argument(
        "--prior-tilt",
        action="store_true",
        help="Use independently measured tilt from --prior",
    )
    group.add_argument(
        "--retrieval-strategy",
        choices=("first-frame", "delayed"),
        default="first-frame",
    )
    group.add_argument(
        "--index", type=Path, help="Directory for the cached orthophoto index"
    )

    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local FlexGlue checkpoint")
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int, help="Exclusive final frame")
    parser.add_argument("--async", dest="asynchronous", action="store_true")
    args = parser.parse_args()

    if args.prior_tilt and args.prior is None:
        parser.error("--prior-tilt requires --prior")
    if args.xy is not None:
        if (
            args.heading is None
            or args.agl is None
            or not np.isfinite(args.agl)
            or args.agl <= 0
        ):
            parser.error("--xy requires both --heading and a positive --agl")
    elif args.heading is not None or args.agl is not None:
        parser.error("--heading and --agl require --xy")
    if not any((args.first_pose, args.prior, args.xy is not None, args.agl_range)):
        parser.error(
            "Supply --first-pose, a coarse prior, or --agl-range for retrieval"
        )
    if args.agl_range and (
        not np.isfinite(args.agl_range).all()
        or not 0 < args.agl_range[0] < args.agl_range[1]
    ):
        parser.error("Supply an increasing, positive height range for retrieval")
    if args.retrieval_strategy == "delayed" and (
        not args.agl_range or args.dsm or args.asynchronous
    ):
        parser.error(
            "Delayed startup uses synchronous DOP-only retrieval with --agl-range"
        )
    if args.index and not args.agl_range:
        parser.error("--index is for map retrieval")
    if not np.isfinite(args.altitude_sigma) or args.altitude_sigma < 0:
        parser.error("Altitude sigma must be nonnegative")

    scene, has_altitude = open_scene(args, parser)
    sigma = args.altitude_sigma if has_altitude else 0.0
    if not has_altitude and args.altitude_sigma > 0:
        print("No synchronized altitude readings were available. Using camera and IMU.")
    start = int(scene.stream.frames[0]) if args.start is None else args.start
    end = int(scene.stream.frames[-1]) + 1 if args.end is None else args.end
    if not scene.stream.frames[0] <= start < end <= scene.stream.frames[-1] + 1:
        parser.error("The requested interval is outside the sensor stream")
    if isinstance(scene, VideoScene) and (start < 0 or end > scene.frame_count):
        parser.error("The requested interval is outside the video")

    prior, elevation = None, args.camera_elevation
    if args.first_pose:
        pose = json.loads(args.first_pose.read_text())
        center = np.asarray(pose["C"], dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            parser.error("The known camera center C must have three finite coordinates")
        prior = pose_fields(pose["R"], center[:2], pose["agl"])
        if elevation is not None and not np.isclose(elevation, center[2]):
            parser.error(
                "--camera-elevation and the known first-frame elevation disagree"
            )
        elevation = float(center[2])
    elif args.prior:
        prior = load_prior(args.prior)
    elif args.xy is not None:
        prior = prior_from_heading(scene.stream, start, args.xy, args.heading, args.agl)
    if args.dsm and (elevation is None or not np.isfinite(elevation)):
        parser.error(
            "A DSM needs --camera-elevation or a known first pose in its height reference"
        )
    if args.camera_elevation is not None and (
        not np.isfinite(args.camera_elevation) or not args.dsm and not args.first_pose
    ):
        parser.error("--camera-elevation requires a DSM or known first pose")

    images = scene.images(kind="any" if args.agl_range else "true")
    try:
        frames = range(start, end)
        surface = (
            load_surface(args.dsm, map_crs=getattr(images, "crs", None))
            if args.dsm
            else None
        )
        if args.agl_range:
            from orthoslam.retrieval.startup import estimate_first_pose, make_localizer

            localizer = make_localizer(
                images,
                scene.K,
                scene.size,
                args.agl_range,
                args.index or args.output / "dop_index",
            )
            localizer.build()
        if args.retrieval_strategy == "delayed":
            from orthoslam.retrieval.delayed import run_delayed

            result, timing = run_delayed(
                scene, images, localizer, frames, sigma, args.checkpoint
            )
        else:
            cache = None
            if args.agl_range:
                cache = estimate_first_pose(
                    localizer, images, scene.K, scene.size, images.frame(start)
                )
                if surface is not None:
                    height = surface(*cache["XY"].T) - elevation
                    valid = np.isfinite(height)
                    cache.update(
                        x=cache["x"][valid], XY=cache["XY"][valid], Z=height[valid]
                    )
            result, timing = run(
                images,
                scene.K,
                scene.size,
                scene.stream,
                frames,
                prior,
                RunOptions(
                    altitude_sigma=sigma, mode="async" if args.asynchronous else "sync"
                ),
                cache=cache,
                first_pose_known=args.first_pose is not None,
                initial_tilt=prior[0] if args.prior_tilt or args.first_pose else None,
                surface=surface,
                elevation=elevation,
                checkpoint=args.checkpoint,
            )
        if elevation is not None:
            for key in ("C", "causal_C", "points"):
                result[key][:, 2] += elevation
        save_run(args.output, result, timing)
        export_visualizations(args.output, images, result, scene.K, scene.size)
    finally:
        images.close()
    print(json.dumps({"poses": timing["poses"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
