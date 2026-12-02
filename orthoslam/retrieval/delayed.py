"""Local VIO followed by the delayed map alignment used for Table 7."""

import time

import cv2
import numpy as np

from ..matching import FlexGlueTurbo
from ..pose_estimator import FrameReader, MapMatcher, RunOptions, estimator_config


def run_delayed(scene, images, localizer, frames, altitude_sigma=0.5, checkpoint=None):
    """Align the existing native window after two consistent keyframe matches."""
    import torch

    from .. import _delayed_system as native

    if not frames:
        raise ValueError("The requested frame range is empty")
    np.random.seed(0)
    torch.manual_seed(0)
    cv2.setRNGSeed(0)
    start = frames[0]
    options = RunOptions(altitude_sigma=altitude_sigma)
    stream = scene.stream
    config = estimator_config(stream, options, native)
    system = native.System(scene.K, *scene.size, config)
    tilt = stream.gravity_attitude(start)
    reader = FrameReader(images, stream, start, options, tilt)
    matcher = MapMatcher(
        images, FlexGlueTurbo(checkpoint=checkpoint), scene.K, scene.size, native=native
    )
    # Keyframe queries reuse the same DINOv2 and RoMa instances.
    localizer.owns_extractor = False
    recent, queries, measurements = {}, [], []

    def match(request):
        image = recent[request.frame]
        if request.kind != native.MatchKind.init:
            return matcher(request, image)
        found = localizer(image)
        queries.append(
            dict(frame=request.frame, accepted=found.success, inliers=found.score)
        )
        if not found.success:
            empty = np.empty((0, 2))
            return native.MatchResult(request.id, False, empty, empty)
        crop, affine = images.crop(*found.oriented_crop(localizer.dop, scene.size), 640)
        return matcher.match_crop(request.id, image, crop, affine)

    system.set_matcher(match)
    begin = time.perf_counter()
    image, gray, attitude, _, altitude, imu = reader.read(start)
    recent[start] = image
    if not system.initialize_vio(
        start, reader.time(start), gray, attitude, altitude, imu
    ):
        raise RuntimeError("Native VIO initialization failed")
    init_s = time.perf_counter() - begin
    for frame in frames[1:]:
        image, gray, attitude, gyro, altitude, imu = reader.read(frame)
        recent[frame] = image
        if len(recent) > 4:
            del recent[next(iter(recent))]
        output = system.process(
            frame, reader.time(frame), gray, attitude, gyro, altitude, imu
        )
        measurements.append(dict(output.timing_ms))

    elapsed = time.perf_counter() - begin
    all_poses = system.frame_poses()
    poses = all_poses if system.map_aligned else []
    ids = np.array([p.frame for p in poses], dtype=np.int64)
    R = np.array([p.R for p in poses]).reshape(-1, 3, 3)
    C = np.array([p.C for p in poses]).reshape(-1, 3)
    causal_R = np.array([p.R_causal for p in poses]).reshape(-1, 3, 3)
    causal_C = np.array([p.C_causal for p in poses]).reshape(-1, 3)
    causal_R[ids < system.align_frame] = np.nan
    causal_C[ids < system.align_frame] = np.nan
    points, anchored, triangulated = system.landmark_points(
        list(range(system.num_landmarks))
    )
    result = dict(
        frames=ids,
        timestamps=np.array([reader.time(f) for f in ids]),
        R=R,
        C=C,
        causal_R=causal_R,
        causal_C=causal_C,
        points=points,
        anchored=anchored,
        triangulated=triangulated,
        keyframes=np.array(
            [item[0] for item in system.keyframe_poses()], dtype=np.int64
        ),
    )
    timing = dict(
        elapsed_s=elapsed,
        initialization_s=init_s,
        processing_s=elapsed - init_s,
        frames_requested=len(frames),
        poses=int((ids >= system.align_frame).sum()),
        aligned=system.map_aligned,
        first_map_pose=system.align_frame,
        anchor_keyframe=system.align_kf_frame,
        retrieval=queries,
        per_frame_ms=measurements,
        map_matching_s=matcher.durations,
    )
    return result, timing
