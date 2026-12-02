"""Robust orthographic map pose fitting with a soft attitude prior."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from orthoslam.geometry import hom


PROTOCOL = {
    "pixel_threshold": 4.0,
    "pixel_sigma": 1.0,
    "min_inliers": 30,
    "min_fraction": 0.1,
    "max_trials": 1024,
    "min_trials": 64,
    "confidence": 0.999,
    "refine_steps": 3,
}


@dataclass
class MapPose:
    R: np.ndarray
    xy: np.ndarray
    inliers: int
    cost: float


def linear_ortho_gravity(K, x, XY, R_tilt):
    """Known-vertical 3-point solver, Larsson et al. ICCV 2021, supplement Sec. 7.

    With world vertical aligned to the orthographic rays, write C_xy = Rz T.
    The incidence equations are linear in (cos(yaw), sin(yaw), Tx, Ty).
    The two homogeneous signs are disambiguated by horizontal cheirality.
    This implements established geometry; it is not a new minimal solver.
    """
    if len(x) < 3:
        raise ValueError("Known-vertical estimation requires at least three matches")
    xy = np.asarray(XY, float)
    center = xy.mean(axis=0)
    scale = float(np.sqrt(np.mean(np.sum((xy - center) ** 2, axis=1))))
    if not np.isfinite(scale) or scale < 1e-9:
        raise np.linalg.LinAlgError("Degenerate reference coordinates")
    q = (xy - center) / scale
    bearings = hom(x) @ np.linalg.inv(K).T @ R_tilt.T
    norms = np.linalg.norm(bearings[:, :2], axis=1)
    if np.any(norms < 1e-10):
        raise np.linalg.LinAlgError(
            "Vertical perspective bearing has no horizontal direction"
        )
    a, b = (bearings[:, :2] / norms[:, None]).T
    A = np.column_stack([a * q[:, 1] - b * q[:, 0], -a * q[:, 0] - b * q[:, 1], b, -a])
    _, singular, vt = np.linalg.svd(A, full_matrices=len(A) < 4)
    if singular[2] < 1e-10 * singular[0]:
        raise np.linalg.LinAlgError("Degenerate known-vertical sample")
    v = vt[-1]
    norm = np.linalg.norm(v[:2])
    if norm < 1e-10:
        raise np.linalg.LinAlgError("Undefined yaw")
    v = v / norm
    best = None
    for sign in (1.0, -1.0):
        c, s, tx, ty = sign * v
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        Cxy = center + scale * (Rz[:2, :2] @ [tx, ty])
        dh = bearings[:, :2] @ Rz[:2, :2].T
        front = float(np.mean(np.sum(dh * (xy - Cxy), axis=1) > 0))
        if best is None or front > best[0]:
            best = (front, Rz @ R_tilt, Cxy)
    if best[0] < 0.9:
        raise np.linalg.LinAlgError("No cheirality-consistent known-vertical solution")
    return best[1], best[2]


def residuals(Kinv, pixels, map_xy, R, xy):
    """Pixel distance to an epipolar line and horizontal cheirality."""
    delta = map_xy - xy
    normal = np.column_stack((-delta[:, 1], delta[:, 0], np.zeros(len(delta))))
    line = normal @ R @ Kinv
    norm = np.linalg.norm(line[:, :2], axis=1)
    residual = np.sum(pixels * line, axis=1) / np.maximum(norm, 1e-12)
    direction = pixels @ Kinv.T @ R.T
    front = (np.sum(direction[:, :2] * delta, axis=1) > 0) & (norm > 1e-12)
    return residual, front


def linear_pose(K, uv, xy):
    """Normalized DLT with an economy SVD for nonminimal match sets."""
    bearings = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T
    center = xy.mean(0)
    spread = np.mean(np.linalg.norm(xy - center, axis=1))
    if spread < 1e-9:
        raise np.linalg.LinAlgError("Degenerate map coordinates")
    scale = np.sqrt(2.0) / spread
    T = np.array(
        [
            [scale, 0.0, -scale * center[0]],
            [0.0, scale, -scale * center[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    normalized = np.c_[xy, np.ones(len(xy))] @ T.T
    design = np.einsum("ni,nj->nij", bearings, normalized).reshape(len(uv), 9)
    _, _, vt = np.linalg.svd(design, full_matrices=len(uv) < 9)
    F = vt[-1].reshape(3, 3)
    nadir = np.linalg.svd(F)[2][-1]
    if abs(nadir[2]) < 1e-12:
        raise np.linalg.LinAlgError("Undefined camera position")
    camera = center + nadir[:2] / nadir[2] / scale
    B = np.array([[0.0, -1.0], [1.0, 0.0], [0.0, 0.0]])
    best = None
    for sign in (1.0, -1.0):
        u, _, vt = np.linalg.svd(sign * F[:, :2] @ B.T)
        R = (u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt).T
        directions = bearings @ R.T
        front = np.mean(np.sum(directions[:, :2] * (xy - camera), axis=1) > 0)
        if best is None or front > best[0]:
            best = front, R
    return best[1], camera


def first_pose(K, uv, map_xy, prior_R, tilt_sigma, heading_sigma, seed=160):
    """Robust 5-DoF map pose; altitude remains a separate datum."""
    uv, map_xy, prior_R = map(np.asarray, (uv, map_xy, prior_R))
    n = len(uv)
    required = max(PROTOCOL["min_inliers"], math.ceil(PROTOCOL["min_fraction"] * n))
    if n < required:
        return None
    if not (
        np.isfinite(uv).all()
        and np.isfinite(map_xy).all()
        and tilt_sigma > 0
        and heading_sigma > 0
    ):
        raise ValueError("Invalid matches or attitude uncertainty")
    Kinv = np.linalg.inv(K)
    pixels = np.c_[uv, np.ones(n)]
    threshold = PROTOCOL["pixel_threshold"]
    # Local map coordinates keep numeric derivatives independent of UTM size.
    origin = np.mean(map_xy, axis=0)
    local = map_xy - origin
    rng = np.random.default_rng(seed)
    best = None

    def score(R, xy):
        residual, front = residuals(Kinv, pixels, local, R, xy)
        mask = (np.abs(residual) < threshold) & front
        cost = np.minimum(np.abs(residual), threshold)
        cost[~front] = threshold
        return (int(mask.sum()), -float(cost.sum())), mask

    def refine(R0, xy0, mask):
        def unpack(p):
            return Rotation.from_rotvec(p[:3]).as_matrix() @ R0, xy0 + p[3:]

        def objective(p):
            R, xy = unpack(p)
            data = residuals(Kinv, pixels[mask], local[mask], R, xy)[0]
            delta = Rotation.from_matrix(R @ prior_R.T).as_rotvec()
            # Full-rotation increments are permitted. This is a finite soft
            # prior, not an exact vertical or reference-derived correction.
            prior = delta / np.array([tilt_sigma, tilt_sigma, heading_sigma])
            return np.r_[data / PROTOCOL["pixel_sigma"], prior]

        fit = least_squares(
            objective,
            np.zeros(5),
            loss="huber",
            f_scale=2.0,
            max_nfev=100,
            x_scale="jac",
        )
        return unpack(fit.x)

    def consider(R, xy, optimize=True):
        nonlocal best
        if not np.isfinite(R).all() or not np.isfinite(xy).all():
            return
        key, mask = score(R, xy)
        if best is not None and key <= best[0]:
            return
        candidate = (key, R, xy, mask)
        if optimize and key[0] >= required:
            for _ in range(PROTOCOL["refine_steps"]):
                R1, xy1 = refine(R, xy, mask)
                key1, mask1 = score(R1, xy1)
                if key1 > candidate[0]:
                    candidate = (key1, R1, xy1, mask1)
                if np.array_equal(mask1, mask):
                    break
                R, xy, mask = R1, xy1, mask1
                if mask.sum() < required:
                    break
        if best is None or candidate[0] > best[0]:
            best = candidate

    # Deterministic all-match proposals cheaply cover high-consensus crops.
    for solver in (
        lambda: linear_pose(K, uv, local),
        lambda: linear_ortho_gravity(K, uv, local, prior_R),
    ):
        try:
            consider(*solver())
        except (ValueError, np.linalg.LinAlgError):
            pass
    budget = PROTOCOL["max_trials"]
    trial = 0
    while trial < budget:
        ids = rng.choice(n, 8, replace=False)
        try:
            consider(*linear_pose(K, uv[ids], local[ids]))
        except (ValueError, np.linalg.LinAlgError):
            pass
        # A known-vertical sample is only a proposal. Its nonlinear refinement
        # has the same free rotation and soft prior as the full DLT proposal.
        try:
            consider(*linear_ortho_gravity(K, uv[ids[:3]], local[ids[:3]], prior_R))
        except (ValueError, np.linalg.LinAlgError):
            pass
        trial += 1
        if best is not None and best[0][0] >= required:
            fraction = best[0][0] / n
            probability = np.clip(fraction**8, 1e-15, 1 - 1e-15)
            needed = math.ceil(
                math.log1p(-PROTOCOL["confidence"]) / math.log1p(-probability)
            )
            budget = min(budget, max(PROTOCOL["min_trials"], needed))
    if best is None or best[0][0] < required:
        return None
    key, R, xy, mask = best
    # Refit the consensus once with the declared prior even if its count does
    # not increase; all returned poses use the same estimation objective.
    R, xy = refine(R, xy, mask)
    key, mask = score(R, xy)
    if key[0] < required:
        return None
    # Flat terrain has weak image-only tilt directions. The finite attitude
    # measurement supplies real information in those directions and therefore
    # belongs in the observability check. Also retain image-only conditioning.
    columns = []
    prior_columns = []
    for j, eps in enumerate([1e-5, 1e-5, 1e-5, 1e-3, 1e-3]):
        step = np.zeros(5)
        step[j] = eps
        plus = residuals(
            Kinv,
            pixels[mask],
            local[mask],
            Rotation.from_rotvec(step[:3]).as_matrix() @ R,
            xy + step[3:],
        )[0]
        minus = residuals(
            Kinv,
            pixels[mask],
            local[mask],
            Rotation.from_rotvec(-step[:3]).as_matrix() @ R,
            xy - step[3:],
        )[0]
        columns.append((plus - minus) / (2 * eps))
        scale = np.array([tilt_sigma, tilt_sigma, heading_sigma])
        plus_prior = (
            Rotation.from_matrix(
                Rotation.from_rotvec(step[:3]).as_matrix() @ R @ prior_R.T
            ).as_rotvec()
            / scale
        )
        minus_prior = (
            Rotation.from_matrix(
                Rotation.from_rotvec(-step[:3]).as_matrix() @ R @ prior_R.T
            ).as_rotvec()
            / scale
        )
        prior_columns.append((plus_prior - minus_prior) / (2 * eps))
    data_jac = np.column_stack(columns) / PROTOCOL["pixel_sigma"]
    singular = np.linalg.svd(
        np.vstack([data_jac, np.column_stack(prior_columns)]), compute_uv=False
    )
    if singular[-1] <= singular[0] * 1e-8:
        return None
    return MapPose(R, xy + origin, key[0], -key[1])
