"""Geometry for an independent Kume et al. CVIU 2015 reproduction."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def frame_angles(rotvec_wc, C, map_cam, map_rays, map_xy):
    """Eqs. (9)-(10), using every match in a frame including invalid rays."""
    R = Rotation.from_rotvec(rotvec_wc).as_matrix()
    d = np.einsum("nji,nj->ni", R[map_cam], np.c_[map_rays, np.ones(len(map_rays))])[
        :, :2
    ]
    target = map_xy - C[map_cam, :2]
    angles = np.degrees(
        np.arctan2(
            np.abs(d[:, 0] * target[:, 1] - d[:, 1] * target[:, 0]),
            np.sum(d * target, axis=1),
        )
    )
    invalid = (np.linalg.norm(d, axis=1) < 1e-10) | (
        np.linalg.norm(target, axis=1) < 1e-10
    )
    angles[invalid] = np.inf
    return {int(i): float(angles[map_cam == i].mean()) for i in np.unique(map_cam)}


def separated_sample(
    frame_ids, centroids, rng, count=4, separation_m=25.0, attempts=1000
):
    """Paper Sec. 4.2: pairwise-separated mean aerial-match positions."""
    if len(frame_ids) < count:
        raise ValueError("Fewer locally verified frames than the fixed sample count")
    for _ in range(attempts):
        ids = rng.choice(len(frame_ids), count, replace=False)
        xy = centroids[ids]
        distance = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        if np.all(distance[np.triu_indices(count, 1)] > separation_m):
            return np.asarray(frame_ids)[ids]
    raise ValueError("Cannot sample frames with the fixed spatial separation")


def similarity(source, target):
    """Least-squares 3D similarity from SfM camera centres to noisy GPS fixes."""
    source, target = np.asarray(source), np.asarray(target)
    x, y = source - source.mean(0), target - target.mean(0)
    U, s, Vt = np.linalg.svd(y.T @ x)
    D = np.diag([1.0, 1.0, np.linalg.det(U @ Vt)])
    R = U @ D @ Vt
    scale = float(np.sum(s * np.diag(D)) / np.sum(x * x))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Degenerate GPS similarity")
    t = target.mean(0) - scale * R @ source.mean(0)
    return scale, R, t


def gravity_rectify(gray, K, up_camera, max_side=1024):
    """Rotate the image onto a plane perpendicular to measured gravity.

    Yaw is unconstrained. SIFT and similarity RANSAC estimate the remaining
    in-plane rotation and scale. Image resizing is declared in the protocol.
    """
    z = -np.asarray(up_camera, float)
    z /= np.linalg.norm(z)
    x = np.array([1.0, 0.0, 0.0]) - z * z[0]
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, 1.0, 0.0]) - z * z[1]
    x /= np.linalg.norm(x)
    B = np.stack([x, np.cross(z, x), z])
    H = K @ B @ np.linalg.inv(K)
    h, w = gray.shape
    corners = (
        np.array(
            [
                [0.0, 0.0, 1.0],
                [w - 1.0, 0.0, 1.0],
                [w - 1.0, h - 1.0, 1.0],
                [0.0, h - 1.0, 1.0],
            ]
        )
        @ H.T
    )
    if np.any(corners[:, 2] <= 1e-5):
        raise ValueError("Image crosses the gravity-plane horizon")
    corners = corners[:, :2] / corners[:, 2:]
    lo, hi = corners.min(0), corners.max(0)
    scale = min(1.0, max_side / float(max(hi - lo)))
    T = np.array(
        [[scale, 0.0, -scale * lo[0]], [0.0, scale, -scale * lo[1]], [0.0, 0.0, 1.0]]
    )
    H = T @ H
    size = tuple(np.maximum(1, np.ceil(scale * (hi - lo) + 1)).astype(int))
    warped = cv2.warpPerspective(gray, H, size)
    valid = cv2.warpPerspective(
        np.full_like(gray, 255), H, size, flags=cv2.INTER_NEAREST
    )
    valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
    return warped, valid, H
