"""Run the estimator on a calibrated image and sensor sequence."""

from dataclasses import dataclass
from pathlib import Path
import json
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import hom
from .matching import FlexGlueTurbo, crop_from_estimate
from .queued_replay import run_queued


@dataclass(frozen=True)
class RunOptions:
    altitude_sigma: float = 0.5
    use_imu: bool = True
    map_constraints: str = "joint"
    mode: str = "sync"
    seed: int = 0
    initial_tilt_deg: float = 0.0
    imu_axes_deg: float = 0.0


class FrameReader:
    def __init__(self, images, stream, start, options, tilt):
        self.images = images
        self.stream = stream
        self.start = start
        self.options = options
        self.tilt = tilt
        self.imu_rotation = (
            Rotation.from_rotvec(
                [np.radians(options.imu_axes_deg), 0.0, 0.0]
            ).as_matrix()
            @ stream.Q
        )
        self.last_time = stream.time(start)
        self.height_origin = stream.altitude[stream.index(start)]

    def time(self, frame):
        return self.stream.time(frame)

    def read(self, frame):
        rgb = self.images.frame(frame)
        gray = cv2.cvtColor(
            cv2.resize(rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        )
        attitude = None
        if frame == self.start:
            rotation = Rotation.from_rotvec(
                [np.radians(self.options.initial_tilt_deg), 0.0, 0.0]
            ).as_matrix()
            attitude = self.tilt @ rotation.T
        altitude = None
        if self.options.altitude_sigma > 0:
            altitude = float(
                self.stream.altitude[self.stream.index(frame)] - self.height_origin
            )
        imu = None
        if self.options.use_imu:
            stamp = self.time(frame)
            lo, hi = np.searchsorted(
                self.stream.imu_times, [self.last_time, stamp], side="right"
            )
            readings = self.stream.imu[lo:hi]
            imu = np.c_[
                self.stream.imu_times[lo:hi],
                readings[:, :3] @ self.imu_rotation.T,
                readings[:, 3:] @ self.imu_rotation.T,
            ]
            self.last_time = stamp
        return rgb, gray, attitude, None, altitude, imu


class MapMatcher:
    def __init__(
        self, images, model, K, size, surface=None, elevation=None, native=None
    ):
        self.images = images
        self.model = model
        self.K = K
        self.size = size
        self.surface = surface
        self.elevation = elevation
        if native is None:
            from . import orthoslam_system as native
        self.native = native
        self.durations = []

    def match(self, request_id, image, rotation, center, agl, padding):
        begin = time.perf_counter()
        crop, transform = crop_from_estimate(
            self.images,
            self.K,
            rotation,
            np.asarray(center)[:2],
            max(agl, 10.0),
            self.size,
            pad_m=padding,
        )
        return self.match_crop(request_id, image, crop, transform, begin=begin)

    def match_crop(self, request_id, image, crop, transform, *, begin=None):
        if begin is None:
            begin = time.perf_counter()
        image_xy, map_xy, _ = self.model(image, crop)
        image_xy = (image_xy + 0.5) * (np.asarray(self.size) / image.shape[1::-1]) - 0.5
        map_xy = hom(map_xy) @ transform.T
        height = None
        if self.surface is not None:
            height = self.surface(map_xy[:, 0], map_xy[:, 1]) - self.elevation
            valid = np.isfinite(height)
            image_xy, map_xy, height = image_xy[valid], map_xy[valid], height[valid]
        self.durations.append(time.perf_counter() - begin)
        return self.native.MatchResult(request_id, True, image_xy, map_xy, height)

    def __call__(self, request, image):
        return self.match(
            request.id, image, request.R, request.C, request.agl, request.pad_m
        )


def estimator_config(stream, options, native=None):
    if native is None:
        from . import orthoslam_system as native

    cfg = native.SystemConfig()
    cfg.imu_sig_deg = 0.3
    cfg.imu_sig_min = 0.02
    cfg.imu_adaptive = options.use_imu
    cfg.inertial = options.use_imu
    cfg.free_triangulation_ratio = 0.03
    cfg.baro_sig = options.altitude_sigma
    cfg.dop_latency_frames = 2 if options.mode == "sync" else 0
    cfg.backend.max_kfs = 8
    cfg.backend.marginalize_tilt_priors = True
    cfg.reseat_min_inliers = 600
    cfg.reseat_big_m = 10.0
    cfg.reseat_confirm_rel = 0.0
    cfg.seed = options.seed
    if options.map_constraints in {"pose", "startup"}:
        cfg.ba_map_sigma = 1e6
    cfg.ba_pose_priors = options.map_constraints != "landmarks"
    if options.use_imu:
        (
            cfg.backend.gyro_noise,
            cfg.backend.accel_noise,
            cfg.backend.gyro_bias_walk,
            cfg.backend.accel_bias_walk,
        ) = stream.noise
        cfg.backend.init_ba_sigma = 0.2
        cfg.init_gyro_bias = stream.Q @ stream.metadata.get(
            "prefix_gyro_mean", [0.0, 0.0, 0.0]
        )
    else:
        cfg.imu_sig_deg = cfg.inertial_attitude_sigma_deg
    return cfg


def run(
    images,
    K,
    size,
    stream,
    frames,
    prior,
    options=RunOptions(),
    *,
    cache=None,
    first_pose_known=False,
    initial_tilt=None,
    surface=None,
    elevation=None,
    match_images=None,
    checkpoint=None,
):
    """Return causal poses, refined poses, landmarks, and processing measurements."""
    import torch
    from . import orthoslam_system as native

    frames = list(frames)
    if not frames or any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError("Frames must be nonempty and increasing")
    if surface is not None and elevation is None:
        raise ValueError(
            "A DSM requires the first camera elevation in its height reference"
        )
    np.random.seed(options.seed)
    torch.manual_seed(options.seed)
    model = FlexGlueTurbo(checkpoint=checkpoint)
    config = estimator_config(stream, options)
    system = native.System(K, *size, config)
    start = frames[0]
    tilt = stream.gravity_attitude(start) if initial_tilt is None else initial_tilt
    reader = FrameReader(images, stream, start, options, tilt)
    map_matcher = MapMatcher(match_images or images, model, K, size, surface, elevation)

    def initialize(frame):
        image, gray, attitude, _, altitude, _ = reader.read(frame)
        if cache is None:
            rotation, center, agl = prior
            matches = MapMatcher(images, model, K, size, surface, elevation).match(
                -1, image, rotation, center, agl, 10.0
            )
            initial_rotation, initial_xy = (
                (rotation, center) if first_pose_known else (None, None)
            )
        else:
            matches = native.MatchResult(
                -1, True, cache["x"], cache["XY"], cache.get("Z")
            )
            initial_rotation, initial_xy = cache["R"], cache["C"][:2]
        if not system.initialize(
            frame,
            reader.time(frame),
            gray,
            attitude,
            None,
            matches,
            altitude,
            initial_rotation,
            initial_xy,
        ):
            raise RuntimeError(
                "The first image could not be localized in the orthophoto"
            )
        center = system.keyframe_poses()[0][2]
        if (
            cache is None
            and not first_pose_known
            and np.linalg.norm(center[:2] - prior[1]) > 35
        ):
            raise RuntimeError(
                "The first map pose is more than 35 m from the supplied prior"
            )

    def match(request, image):
        if options.map_constraints == "startup":
            return native.MatchResult(
                request.id, False, np.empty((0, 2)), np.empty((0, 2))
            )
        return map_matcher(request, image)

    measurements, frame_stats = [], []

    def record(output):
        measurements.append(dict(output.timing_ms))
        frame_stats.append(
            (output.frame, output.n_tracked, output.n_map_tracked, output.keyframe)
        )

    begin = time.perf_counter()
    initialize(start)
    initialization_s = time.perf_counter() - begin
    arrivals = None
    async_rate = None
    if options.mode == "async" and len(frames) > 1:
        processing_s, buffer = run_queued(system, reader, match, frames, record)
        elapsed = time.perf_counter() - begin
        arrivals, dropped = buffer.offered, buffer.dropped
        if buffer.last_offered_s:
            async_rate = arrivals / buffer.last_offered_s
    else:
        system.set_matcher(lambda request: match(request, recent[request.frame]))
        recent = {}
        for frame in frames[1:]:
            image, gray, attitude, gyro, altitude, imu = reader.read(frame)
            recent[frame] = image
            if len(recent) > 4:
                del recent[next(iter(recent))]
            output = system.process(
                frame, reader.time(frame), gray, attitude, gyro, altitude, imu
            )
            record(output)
        dropped = 0
        elapsed = time.perf_counter() - begin
        processing_s = elapsed - initialization_s

    poses = system.frame_poses()
    points, anchored, triangulated = system.landmark_points(
        list(range(system.num_landmarks))
    )
    stats = np.asarray(frame_stats, dtype=int).reshape(-1, 4)
    relief = [
        entry["relief"]
        for entry in system.log()
        if "relief" in entry and entry["fix"] in (0, 3)
    ]
    result = dict(
        statistics_frames=stats[:, 0],
        tracks=stats[:, 1],
        map_tracks=stats[:, 2],
        is_keyframe=stats[:, 3].astype(bool),
        matched_relief_m=np.asarray(relief),
        frames=np.array([p.frame for p in poses]),
        timestamps=np.array([stream.time(p.frame) for p in poses]),
        R=np.array([p.R for p in poses]),
        C=np.array([p.C for p in poses]),
        causal_R=np.array([p.R_causal for p in poses]),
        causal_C=np.array([p.C_causal for p in poses]),
        keyframes=np.array([item[0] for item in system.keyframe_poses()]),
        points=points,
        anchored=anchored,
        triangulated=triangulated,
    )
    timing = dict(
        elapsed_s=elapsed,
        initialization_s=initialization_s,
        processing_s=processing_s,
        async_input_frames=arrivals,
        async_input_fps=async_rate,
        output_poses_per_s=(len(poses) - 1) / processing_s if processing_s else None,
        dropped_percent=100 * dropped / arrivals if arrivals else 0.0,
        frames_requested=len(frames),
        poses=len(poses),
        dropped=dropped,
        match_s=map_matcher.durations,
        per_frame_ms=measurements,
    )
    return result, timing


def save_run(output, result, timing):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "trajectory.tmp").open("wb") as file:
        np.savez_compressed(file, **result)
    (output / "trajectory.tmp").replace(output / "trajectory.npz")
    (output / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
