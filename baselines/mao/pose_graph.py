"""Motion and position factors for the Mao et al. adaptation."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


from orthoslam.geometry import project


def world_to_cv(R: np.ndarray, C: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(R).T
    return cv2.Rodrigues(W)[0], -W @ np.asarray(C).reshape(3, 1)


def cv_to_world(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = cv2.Rodrigues(rvec)[0]
    R = W.T
    return R, (-R @ np.asarray(tvec).reshape(3)).reshape(3)


@dataclass(frozen=True)
class GraphNoise:
    relative_position_m: float = 0.5
    relative_rotation_deg: float = 1.0
    absolute_position_m: float = 1.0
    absolute_huber_norm: float = 2.0

    def validate(self):
        if any(not np.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Invalid graph noise")


def translation_consensus(points, xy, threshold_m=9.0, minimum=15):
    shifts = np.asarray(xy, float) - np.asarray(points, float)[:, :2]
    if len(shifts) < minimum or not np.isfinite(shifts).all():
        raise ValueError("Insufficient finite translation correspondences")
    # Count votes in chunks to bound memory.
    counts = np.concatenate(
        [
            np.sum(
                np.linalg.norm(a[:, None] - shifts[None], axis=2) <= threshold_m, axis=1
            )
            for a in np.array_split(shifts, max(1, int(np.ceil(len(shifts) / 64))))
        ]
    )
    best = int(np.argmax(counts))
    mask = np.linalg.norm(shifts - shifts[best], axis=1) <= threshold_m
    if mask.sum() < minimum:
        raise ValueError("Insufficient translation consensus")
    return np.r_[shifts[mask].mean(0), 0.0], mask


def geopose(K, R, C, points, pixels, xy, *, seed=160):
    """Estimate a map pose from a metric VINS-Mono keyframe."""

    points, pixels, xy = [np.asarray(x, float) for x in (points, pixels, xy)]
    n = len(points)
    if points.shape != (n, 3) or pixels.shape != (n, 2) or xy.shape != (n, 2):
        raise ValueError("Inconsistent per-camera match arrays")
    uv, depth = project(K, R, C, points)
    selected = (
        (depth > 0)
        & np.isfinite(points).all(1)
        & (np.linalg.norm(uv - pixels, axis=1) < 8.0)
    )
    if selected.sum() <= 20:
        raise ValueError("At most 20 reprojection-selected points")
    # The track count is checked before filtering to successful map matches.
    ids = np.flatnonzero(selected & np.isfinite(xy).all(1))
    shift, consensus = translation_consensus(points[ids], xy[ids])
    ids = ids[consensus]
    obj = np.ascontiguousarray(points[ids] + shift, np.float64)
    img = np.ascontiguousarray(pixels[ids], np.float64)
    rv, tv = world_to_cv(R, C + shift)
    cv2.setRNGSeed(seed)
    ok, rv, tv, inliers = cv2.solvePnPRansac(
        obj,
        img,
        K,
        None,
        rv,
        tv,
        useExtrinsicGuess=True,
        iterationsCount=100,
        reprojectionError=8.0,
        confidence=0.99,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok or inliers is None or len(inliers) < 15:
        raise ValueError("Insufficient PnP consensus")
    inside = inliers[:, 0]
    ok, rv, tv = cv2.solvePnP(
        obj[inside],
        img[inside],
        K,
        None,
        rv,
        tv,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    Rg, Cg = cv_to_world(rv, tv)
    if (
        not ok
        or not np.isfinite(Cg).all()
        or np.any((obj[inside] - Cg) @ Rg[:, 2] <= 0)
    ):
        raise ValueError("Invalid PnP solution")
    return (
        Rg,
        Cg,
        dict(
            selected=int(selected.sum()),
            registration_inliers=int(len(ids)),
            pnp_inliers=int(len(inside)),
            translation=shift.tolist(),
            map_indices=ids[inside].tolist(),
        ),
    )


def relative_measurements(R, C):
    inverse = R[:-1].transpose(0, 2, 1)
    return inverse @ R[1:], np.einsum("nij,nj->ni", inverse, C[1:] - C[:-1])


def graph_residuals(R, C, relative_R, relative_t, geo_C, noise=GraphNoise()):
    """Eq. (13) quaternion-vector residual and Eq. (14) absolute positions."""
    predicted_R, predicted_t = relative_measurements(R, C)
    quaternion = Rotation.from_matrix(
        predicted_R @ relative_R.transpose(0, 2, 1)
    ).as_quat()
    quaternion[quaternion[:, 3] < 0] *= -1
    rotation_sigma = np.sin(np.deg2rad(noise.relative_rotation_deg) / 2.0)
    relative = np.c_[
        (predicted_t - relative_t) / noise.relative_position_m,
        quaternion[:, :3] / rotation_sigma,
    ]
    valid = np.isfinite(geo_C).all(1)
    absolute = (C[valid] - geo_C[valid]) / noise.absolute_position_m
    norm = np.linalg.norm(absolute, axis=1)
    robust = np.ones(len(norm))
    large = norm > noise.absolute_huber_norm
    robust[large] = np.sqrt(
        (2 * noise.absolute_huber_norm * norm[large] - noise.absolute_huber_norm**2)
        / norm[large] ** 2
    )
    return np.r_[relative.ravel(), (absolute * robust[:, None]).ravel()]


def preserve_unobserved_orientation(R, C, geo_C, reference_rotation):
    """Retain the initial orientation along unobservable global rotations.

    A single map position leaves all rotations free. Collinear positions
    leave rotation about their line free.
    """
    geo = np.asarray(geo_C)[np.isfinite(geo_C).all(axis=1)]
    origin = geo[0]
    _, s, vt = np.linalg.svd(geo - origin, full_matrices=True)
    tolerance = 1e-10 * max(1.0, float(s[0]))
    rank = int(np.sum(s > tolerance))
    desired = reference_rotation @ R[0].T
    Q = np.eye(3)
    if rank == 0:
        Q = desired
    elif rank == 1:
        axis = vt[0]
        q = Rotation.from_matrix(desired).as_quat()
        angle = 2 * np.arctan2(np.dot(q[:3], axis), q[3])
        Q = Rotation.from_rotvec(angle * axis).as_matrix()
    return (
        Q[None] @ R,
        (C - origin) @ Q.T + origin,
        dict(
            absolute_position_rank=rank,
            singular_values_m=s.tolist(),
            unobserved_rotation_dof=3 if rank == 0 else (1 if rank == 1 else 0),
            gauge_rotation_deg=float(np.degrees(Rotation.from_matrix(Q).magnitude())),
        ),
    )


def fuse(
    local_R,
    local_C,
    geo_C,
    *,
    initial=None,
    noise=GraphNoise(),
    max_nfev=100,
):
    """Fit map positions while preserving the relative VIO measurements."""
    noise.validate()
    local_R, local_C, geo_C = [np.asarray(x, float) for x in (local_R, local_C, geo_C)]
    n = len(local_C)
    if (
        n < 2
        or local_R.shape != (n, 3, 3)
        or local_C.shape != (n, 3)
        or geo_C.shape != (n, 3)
    ):
        raise ValueError("Inconsistent pose graph")
    if not np.isfinite(local_R).all() or not np.isfinite(local_C).all():
        raise ValueError("Nonfinite odometry")
    valid = np.isfinite(geo_C).all(1)
    if not valid.any():
        raise ValueError("No georegistered node")
    relative_R, relative_t = relative_measurements(local_R, local_C)
    if initial is None:
        first = np.flatnonzero(valid)[0]
        R0, C0 = local_R.copy(), local_C + geo_C[first] - local_C[first]
    else:
        R0, C0 = [np.asarray(x, float).copy() for x in initial]
    if (
        R0.shape != local_R.shape
        or C0.shape != local_C.shape
        or not np.isfinite(R0).all()
        or not np.isfinite(C0).all()
    ):
        raise ValueError("Invalid graph initial state")

    def unpack(x):
        delta = x.reshape(n, 6)
        return Rotation.from_rotvec(delta[:, :3]).as_matrix() @ R0, C0 + delta[:, 3:]

    def residual(x):
        R, C = unpack(x)
        return graph_residuals(R, C, relative_R, relative_t, geo_C, noise)

    sparse = lil_matrix((6 * (n - 1) + 3 * valid.sum(), 6 * n), dtype=int)
    for i in range(n - 1):
        sparse[6 * i : 6 * i + 6, 6 * i : 6 * i + 12] = 1
    for j, i in enumerate(np.flatnonzero(valid)):
        sparse[6 * (n - 1) + 3 * j : 6 * (n - 1) + 3 * j + 3, 6 * i + 3 : 6 * i + 6] = 1
    start = np.zeros(6 * n)
    before = residual(start)
    linear = (
        dict(tr_solver="exact")
        if n < 50
        else dict(
            jac_sparsity=sparse.tocsr(),
            tr_solver="lsmr",
            tr_options=dict(atol=1e-10, btol=1e-10, maxiter=max(100, 6 * n)),
        )
    )
    fit = least_squares(
        residual, start, max_nfev=max_nfev, ftol=1e-7, xtol=1e-7, gtol=1e-7, **linear
    )
    R, C = unpack(fit.x)
    after = residual(fit.x)
    R, C, gauge = preserve_unobserved_orientation(R, C, geo_C, R0[0])
    checked = graph_residuals(R, C, relative_R, relative_t, geo_C, noise)
    if abs(checked @ checked - after @ after) > 1e-7 * max(1.0, float(after @ after)):
        raise ValueError("Gauge choice changed the pose-graph objective")
    after = checked
    if (
        not np.isfinite(C).all()
        or not np.isfinite(after).all()
        or after @ after > before @ before + 1e-7 * max(1.0, before @ before)
    ):
        raise ValueError(f"Invalid global pose-graph update: {fit.message}")
    return (
        R,
        C,
        dict(
            nodes=n,
            relative_edges=n - 1,
            absolute_edges=int(valid.sum()),
            cost_before=float(before @ before),
            cost_after=float(after @ after),
            nfev=int(fit.nfev),
            converged=bool(fit.success),
            termination=str(fit.message),
            information_scales=vars(noise),
            gauge=gauge,
        ),
    )
