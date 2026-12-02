"""Kume et al. CVIU 2015 Sec. 3.2 local SIFT match verification.

This is the published two-match similarity RANSAC with joint position,
keypoint-scale and keypoint-orientation gates (Eqs. 1-3). It accepts tentative
SIFT pairs from rectified ground images and aerial-image crops. It does not
perform the paper's separate sampled-BA global verification.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def verify(
    ground_xy,
    aerial_xy,
    ground_size,
    aerial_size,
    ground_angle_deg,
    aerial_angle_deg,
    *,
    trials=1000,
    seed=160,
    distance_px=2.0,
    scale_ratio=2.0,
    orientation_deg=40.0,
    minimum=4,
):
    arrays = [
        np.asarray(v, float)
        for v in (
            ground_xy,
            aerial_xy,
            ground_size,
            aerial_size,
            ground_angle_deg,
            aerial_angle_deg,
        )
    ]
    g, a, gs, ass, ga, aa = arrays
    n = len(g)
    if (
        g.shape != (n, 2)
        or a.shape != (n, 2)
        or any(x.shape != (n,) for x in (gs, ass, ga, aa))
        or n < 2
        or not all(np.isfinite(x).all() for x in arrays)
        or np.any(gs <= 0)
        or np.any(ass <= 0)
    ):
        raise ValueError("Invalid tentative SIFT correspondences")
    if (
        trials < 1
        or distance_px <= 0
        or scale_ratio <= 1
        or not 0 < orientation_deg <= 180
        or minimum < 2
    ):
        raise ValueError("Invalid local-verification thresholds")

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(trials):
        i, j = rng.choice(n, 2, replace=False)
        dg, da = g[j] - g[i], a[j] - a[i]
        den = float(dg @ dg)
        if den < 1e-12:
            continue
        cosine = float(dg @ da / den)
        sine = float(np.cross(dg, da) / den)
        s = float(np.hypot(cosine, sine))
        if s <= 1e-10:
            continue
        A = np.array([[cosine, -sine], [sine, cosine]])
        t = a[i] - A @ g[i]
        theta = float(np.degrees(np.arctan2(sine, cosine)))
        position = np.linalg.norm(g @ A.T + t - a, axis=1) < distance_px
        ratio = gs * s / ass
        scale = np.maximum(ratio, 1.0 / ratio) < scale_ratio
        angle = np.abs((ga + theta - aa + 180.0) % 360.0 - 180.0) < orientation_deg
        mask = position & scale & angle
        key = (
            int(mask.sum()),
            -float(
                np.sum(
                    np.minimum(np.linalg.norm(g @ A.T + t - a, axis=1), distance_px)
                    ** 2
                )
            ),
        )
        if best is None or key > best[0]:
            best = (key, mask, s, theta, t)
    if best is None or best[0][0] < minimum:
        raise ValueError("Insufficient local orientation/scale consensus")
    _, mask, s, theta, t = best
    return mask, dict(
        inliers=int(mask.sum()),
        tentative=n,
        scale=s,
        rotation_deg=theta,
        translation_px=t.tolist(),
        thresholds=dict(
            distance_px=distance_px,
            scale_ratio=scale_ratio,
            orientation_deg=orientation_deg,
        ),
        trials=trials,
    )


def position_verify(g, a, seed):
    """Kume's two-pair similarity model, without unavailable SIFT attributes."""
    if len(g) < 4:
        raise ValueError("Fewer than four tentative matches")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1000):
        i, j = rng.choice(len(g), 2, replace=False)
        dg, da = g[j] - g[i], a[j] - a[i]
        den = float(dg @ dg)
        if den < 1e-12:
            continue
        c = float(dg @ da / den)
        s = float((dg[0] * da[1] - dg[1] * da[0]) / den)
        if np.hypot(c, s) < 1e-10:
            continue
        A = np.array([[c, -s], [s, c]])
        t = a[i] - A @ g[i]
        residual = np.linalg.norm(g @ A.T + t - a, axis=1)
        mask = residual < 2.0
        key = (
            int(mask.sum()),
            -float(np.minimum(residual, 2.0) @ np.minimum(residual, 2.0)),
        )
        if best is None or key > best[0]:
            best = key, mask
    if best is None or best[0][0] < 4:
        raise ValueError("Insufficient position-only similarity consensus")
    return best[1]


def associate(g, a, keep, H, A, observations, point_ids):
    q = np.c_[g[keep], np.ones(keep.sum())] @ np.linalg.inv(H).T
    q = q[:, :2] / q[:, 2:]
    xy = np.c_[a[keep], np.ones(keep.sum())] @ A.T
    distance, nearest = cKDTree(observations).query(q, distance_upper_bound=3.0)
    linked = sorted(np.flatnonzero(distance < 3.0), key=lambda j: (distance[j], j))
    seen, unique = set(), []
    for j in linked:
        pid = int(point_ids[nearest[j]])
        if pid not in seen:
            seen.add(pid)
            unique.append(j)
    ix = np.array(unique, int)
    return point_ids[nearest[ix]], xy[ix], observations[nearest[ix]]
