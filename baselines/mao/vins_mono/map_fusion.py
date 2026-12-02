"""Match VINS-Mono keyframes to the full orthophoto and fuse map positions."""

import json

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from baselines.mao.pose_graph import fuse, geopose


class SiftMap:
    def __init__(self, images):
        ortho = cv2.cvtColor(images.dop, cv2.COLOR_RGB2GRAY)
        h, w = ortho.shape
        self.sift = cv2.SIFT_create()
        features, descriptors = [], []
        for y0 in range(5, h - 5, 100):
            grid = [
                cv2.KeyPoint(float(x), float(y), 10.0, 0.0)
                for y in range(y0, min(y0 + 100, h - 5), 10)
                for x in range(5, w - 5, 10)
            ]
            keys, desc = self.sift.compute(ortho, grid)
            if desc is not None:
                features.extend(key.pt for key in keys)
                descriptors.append(desc)
        if not features:
            raise ValueError("The orthophoto has no SIFT descriptors")
        uv = np.asarray(features) + 0.5
        self.xy = np.c_[
            images.left + uv[:, 0] * images.gsd, images.top - uv[:, 1] * images.gsd
        ]
        self.gsd = images.gsd
        self.matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=4), dict(checks=64)
        )
        self.matcher.add([np.concatenate(descriptors)])
        self.matcher.train()

    def match(self, path, pixels, heading, agl, focal):
        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"Could not read {path}")
        scale = agl / (focal * self.gsd)
        if not 0.1 < scale < 10:
            return np.full((len(pixels), 2), np.nan)
        c, s = np.cos(heading), np.sin(heading)
        rotation = scale * np.array([[c, s], [-s, c]])
        height, width = image.shape
        corners = (
            np.array([[0, 0], [width - 1, 0], [0, height - 1], [width - 1, height - 1]])
            @ rotation.T
        )
        low, high = corners.min(axis=0), corners.max(axis=0)
        shift = 16 - low
        size = tuple(np.ceil(high - low + 32).astype(int))
        warped = cv2.warpAffine(image, np.c_[rotation, shift], size)
        uv = pixels @ rotation.T + shift
        valid = (
            np.isfinite(uv).all(axis=1)
            & (uv >= 8).all(axis=1)
            & (uv < np.array(size) - 8).all(axis=1)
        )
        keys = [
            cv2.KeyPoint(*uv[i], 10.0, 0.0, class_id=int(i))
            for i in np.flatnonzero(valid)
        ]
        output = np.full((len(pixels), 2), np.nan)
        if keys:
            keys, descriptors = self.sift.compute(warped, keys)
            if descriptors is not None:
                for match in self.matcher.match(descriptors):
                    output[keys[match.queryIdx].class_id] = self.xy[match.trainIdx]
        return output


def map_fusion(scene, capture, heading):
    manifest = json.loads((capture / "manifest.json").read_text())
    first = manifest["first_frame"]
    K = np.asarray(manifest["K"])
    Q = np.asarray(manifest["R_camera_to_imu"])
    lever = np.asarray(manifest["p_camera_in_imu"])

    def camera(row):
        quaternion = np.asarray(row["quaternion_xyzw"], dtype=float)
        center = np.asarray(row["position"], dtype=float)
        if not np.isfinite(quaternion).all() or not np.isfinite(center).all():
            return None
        attitude = Rotation.from_quat(quaternion).as_matrix()
        return attitude @ Q, center + attitude @ lever

    poses, keyframes, clouds = {}, {}, []
    with (capture / "messages.jsonl").open() as file:
        for line in file:
            row = json.loads(line)
            kind = row["kind"]
            if kind in ("odometry", "keyframe_pose"):
                pose = camera(row)
                if pose is not None:
                    states = poses if kind == "odometry" else keyframes
                    states[row["frame"]] = pose
            elif kind == "keyframe_points":
                clouds.append(row)

    frames = np.array(sorted(poses), dtype=int)
    empty = dict(frames=frames[:0], R=np.empty((0, 3, 3)), C=np.empty((0, 3)))
    if not len(frames) or not clouds:
        return empty
    images = scene.images(kind="any")
    try:
        index = SiftMap(images)
    finally:
        images.close()

    def yaw(R):
        return np.arctan2(R[1, 0], R[0, 0])

    result = []
    gaps = np.flatnonzero(np.diff(frames) > 1) + 1
    for group in np.split(frames, gaps):
        R0, C0 = poses[group[0]]
        turn = Rotation.from_rotvec(
            [0.0, 0.0, heading(first + group[0]) - yaw(R0)]
        ).as_matrix()
        measurements = {}
        for cloud in clouds:
            frame = cloud["frame"]
            if frame < group[0] or frame > group[-1] or frame not in keyframes:
                continue
            local_R, local_C = keyframes[frame]
            points = np.asarray(cloud["points"], dtype=float).reshape(-1, 3)
            pixels = np.asarray(cloud["channels"], dtype=float).reshape(-1, 5)[:, 2:4]
            projection = (points - local_C) @ local_R @ K.T
            with np.errstate(divide="ignore", invalid="ignore"):
                error = np.linalg.norm(
                    projection[:, :2] / projection[:, 2:3] - pixels, axis=1
                )
            good = (projection[:, 2] > 0) & (error < 8) & (pixels != 0).any(axis=1)
            if good.sum() <= 20:
                continue
            points, pixels = (points[good] - C0) @ turn.T, pixels[good]
            R, C = turn @ local_R, turn @ (local_C - C0)
            height = np.median(C[2] - points[:, 2])
            xy = index.match(
                manifest["images"][frame],
                pixels,
                heading(first + frame),
                height,
                K[0, 0],
            )
            try:
                _, estimate, _ = geopose(K, R, C, points, pixels, xy)
            except ValueError:
                continue
            measurements[frame] = max(frame, cloud["arrival_frame"]), estimate
        if not measurements:
            continue
        corrections, arrivals = [], []
        for arrival in sorted({row[0] for row in measurements.values()}):
            current = sorted(f for f, (t, _) in measurements.items() if t <= arrival)
            relative_R = np.stack([turn @ keyframes[f][0] for f in current])
            relative_C = np.stack([turn @ (keyframes[f][1] - C0) for f in current])
            map_C = np.stack([measurements[f][1] for f in current])
            if len(current) == 1:
                fitted_R, fitted_C = relative_R, map_C
            else:
                fitted_R, fitted_C, _ = fuse(relative_R, relative_C, map_C)
            newest = current[-1]
            if newest not in poses:
                continue
            correction = fitted_R[-1] @ poses[newest][0].T
            arrivals.append(arrival)
            corrections.append(
                (correction, fitted_C[-1] - correction @ poses[newest][1])
            )
        for frame in group:
            step = np.searchsorted(arrivals, frame, side="right") - 1
            if step >= 0:
                turn, shift = corrections[step]
                R, C = poses[frame]
                result.append((first + frame, turn @ R, turn @ C + shift))
    if not result:
        return empty
    frames, rotations, centers = zip(*result)
    return dict(
        frames=np.asarray(frames), C=np.asarray(centers), R=np.asarray(rotations)
    )
