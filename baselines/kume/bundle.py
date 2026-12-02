"""Kume et al. gravity-rectified image matching and offline bundle adjustment."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import frame_angles, gravity_rectify, separated_sample, similarity
from .verification import associate, position_verify, verify


def sift_matches(query, mask, orthophoto, seed):
    sift = cv2.SIFT_create(nfeatures=8000)
    first, a = sift.detectAndCompute(query, mask)
    second, b = sift.detectAndCompute(orthophoto, None)
    if a is None or b is None:
        raise ValueError("Insufficient SIFT descriptors")
    matches = [
        pair[0]
        for pair in cv2.BFMatcher().knnMatch(a, b, k=2)
        if len(pair) == 2 and pair[0].distance < 0.8 * pair[1].distance
    ]
    if len(matches) < 4:
        raise ValueError("Insufficient descriptor matches")
    first = [first[m.queryIdx] for m in matches]
    second = [second[m.trainIdx] for m in matches]
    uv, map_uv = (np.array([k.pt for k in keys]) for keys in (first, second))
    keep, _ = verify(
        uv,
        map_uv,
        np.array([k.size for k in first]),
        np.array([k.size for k in second]),
        np.array([k.angle for k in first]),
        np.array([k.angle for k in second]),
        seed=seed,
        trials=1000,
    )
    return uv, map_uv, keep


def prepare(model, image_dir, images, controls, method):
    photographs = sorted(
        (im for im in model.images.values() if im.has_pose),
        key=lambda im: int(Path(im.name).stem),
    )
    frames = np.array([int(Path(im.name).stem) for im in photographs])
    index = {frame: i for i, frame in enumerate(controls["frames"])}
    selected = [index[f] for f in frames]
    gps, up = controls["gps"][selected], controls["up_camera"][selected]
    local_centers = np.asarray([im.projection_center() for im in photographs])
    local_rotations = np.asarray(
        [im.cam_from_world().rotation.matrix().T for im in photographs]
    )
    scale, rotation, translation = similarity(local_centers, gps)
    centers = scale * local_centers @ rotation.T + translation
    rotations = rotation @ local_rotations
    counts = Counter(
        int(p.point3D_id) for im in photographs for p in im.points2D if p.has_point3D()
    )
    ids = sorted(
        pid for pid, count in counts.items() if count >= 2 and pid in model.points3D
    )
    point_index = {pid: i for i, pid in enumerate(ids)}
    points = (
        scale * np.asarray([model.points3D[pid].xyz for pid in ids]) @ rotation.T
        + translation
    )
    native = dict(cam=[], point=[], rays=[])
    matched = dict(map_cam=[], map_ids=[], map_xy=[], map_rays=[])
    if method == "flexglue":
        import torch
        from orthoslam.matching import FlexGlueTurbo

        glue = FlexGlueTurbo()

    for i, (frame, image) in enumerate(zip(frames, photographs)):
        observed = [
            p for p in image.points2D if p.has_point3D() and p.point3D_id in point_index
        ]
        uv = np.asarray([p.xy for p in observed]).reshape(-1, 2)
        pids = np.asarray([point_index[p.point3D_id] for p in observed], dtype=int)
        K = image.camera.calibration_matrix()
        K_inverse = np.linalg.inv(K)

        def rays(pixels):
            projected = np.c_[pixels, np.ones(len(pixels))] @ K_inverse.T
            return projected[:, :2] / projected[:, 2:]

        native["cam"].extend([i] * len(pids))
        native["point"].extend(pids)
        native["rays"].extend(rays(uv))
        if len(pids) < 4:
            continue
        gray = cv2.imread(str(image_dir / image.name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(image_dir / image.name)
        seed = 365 + int(frame)
        try:
            rectified, mask, H = gravity_rectify(gray, K, up[i], 1024)
            if method == "sift":
                crop, A = images.crop(
                    gps[i, :2], 0.0, 25.0, 25.0, max(16, round(50 / images.gsd))
                )
                query_uv, map_uv, keep = sift_matches(
                    rectified, mask, cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), seed
                )
            else:
                lo, hi = np.quantile(points[pids, :2], [0.02, 0.98], axis=0)
                half = (hi - lo) / 2 + 25.0
                crop, A = images.crop(
                    (lo + hi) / 2,
                    0.0,
                    *half,
                    min(4096, max(16, round(2 * half[0] / images.gsd))),
                )
                torch.manual_seed(seed)
                gray_crop = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
                query_uv, map_uv, _ = glue(
                    cv2.cvtColor(rectified, cv2.COLOR_GRAY2RGB),
                    cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2RGB),
                )
                x, y = np.rint(query_uv).astype(int).T
                inside = np.flatnonzero(
                    (x >= 0) & (x < mask.shape[1]) & (y >= 0) & (y < mask.shape[0])
                )
                inside = inside[mask[y[inside], x[inside]] != 0]
                query_uv, map_uv = query_uv[inside], map_uv[inside]
                keep = position_verify(query_uv, map_uv, seed)
            indices, xy, track_uv = associate(query_uv, map_uv, keep, H, A, uv, pids)
        except ValueError:
            continue
        if len(indices) >= 4:
            matched["map_cam"].extend([i] * len(indices))
            matched["map_ids"].extend(indices)
            matched["map_xy"].extend(xy)
            matched["map_rays"].extend(rays(track_uv))
    return dict(
        frames=frames,
        rotvec_wc=Rotation.from_matrix(rotations.transpose(0, 2, 1)).as_rotvec(),
        C=centers,
        X=points,
        **{
            k: np.array(v, dtype=np.int32)
            for k, v in (native | matched).items()
            if k in ("cam", "point", "map_cam", "map_ids")
        },
        **{
            k: np.asarray(v).reshape(-1, 2)
            for k, v in (native | matched).items()
            if k in ("rays", "map_xy", "map_rays")
        },
    )


class RegistrationFailure(RuntimeError):
    """The requested images do not provide enough map support."""


def optimize(data, trials=100, threads=4):
    from . import _kume2015

    cameras = data["map_cam"]
    frame_ids = np.unique(cameras)
    if len(frame_ids) < 4:
        raise RegistrationFailure("At least four matched views are required")
    centroids = np.array([data["map_xy"][cameras == i].mean(axis=0) for i in frame_ids])
    rng = np.random.default_rng(365)
    initial = (data["rotvec_wc"], data["C"], data["X"])

    def solve(value, selected):
        keep = np.isin(cameras, selected)
        return _kume2015.optimize(
            *value,
            data["cam"],
            data["point"],
            data["rays"],
            data["map_ids"][keep],
            data["map_xy"][keep],
            omega=1e-5,
            max_iterations=100,
            threads=threads,
        )

    best = None
    for _ in range(trials):
        sample = separated_sample(frame_ids, centroids, rng, 4, 25.0)
        solution = solve(initial, sample)
        if solution["usable"]:
            means = frame_angles(
                solution["rotvec_wc"],
                solution["C"],
                cameras,
                data["map_rays"],
                data["map_xy"],
            )
            inliers = [i for i, angle in means.items() if angle < 5.0]
            if best is None or len(inliers) > len(best[1]):
                best = solution, inliers
            if len(inliers) == len(frame_ids):
                break
    if best is None or len(best[1]) < 4:
        raise RegistrationFailure("Fewer than four inlier views")
    solution, inliers = best
    final = solve(tuple(solution[k] for k in ("rotvec_wc", "C", "X")), inliers)
    if not final["usable"]:
        raise RuntimeError("Final inlier bundle adjustment failed")
    return dict(
        frames=data["frames"],
        C=final["C"],
        X=final["X"],
        R=Rotation.from_rotvec(final["rotvec_wc"]).as_matrix().transpose(0, 2, 1),
    )
