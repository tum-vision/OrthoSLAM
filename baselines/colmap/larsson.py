"""Larsson et al., ICCV 2021, Secs. 3, 4.2, 5.4.

Generalized perspective rays are registered to an orthographic image. The
unknowns are a proper rotation, positive scale and horizontal translation.
Vertical translation is a gauge, never estimated from a 2D map.

The six-point solver uses the paper's polynomial constraints with a numerical
Macaulay/action-matrix construction, rather than its unavailable generated
170x186 elimination template. Candidate roots must pass the original equations
and physical checks. RANSAC and nonlinear refinement use geometric ray-line
distance in map metres. No reference poses or map heights enter this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.linalg import qr
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass
class Similarity:
    Q: np.ndarray
    scale: float
    t: np.ndarray


def ray_errors(model, centers, bearings, xy):
    """Signed perpendicular distance and forward ray depth, in map metres."""
    c = model.scale * centers @ model.Q.T + model.t
    d = bearings @ model.Q.T
    delta = xy - c[:, :2]
    norm = np.linalg.norm(d[:, :2], axis=1)
    error = (d[:, 1] * delta[:, 0] - d[:, 0] * delta[:, 1]) / np.maximum(norm, 1e-12)
    depth = np.sum(delta * d[:, :2], axis=1) / np.maximum(norm**2, 1e-24)
    error[norm < 1e-8] = np.inf
    return error, depth


def generalized_design(centers, bearings, xy):
    # Eq. (36), with c denoting the positive camera center; the paper's
    # projection convention writes the ray as lambda*x - s*c instead.
    return np.c_[
        np.einsum("ni,nj->nij", np.c_[xy, np.ones(len(xy))], bearings).reshape(-1, 9),
        -np.cross(centers, bearings),
    ]


def _decode(E, h):
    normalizer = 0.5 * (np.linalg.norm(E[0]) + np.linalg.norm(E[1]))
    if normalizer < 1e-10:
        raise ValueError("Zero ortho-perspective matrix")
    E, h = E / normalizer, h / normalizer
    row1, row2 = -E[1], E[0]
    Q = np.array([row1, row2, np.cross(row1, row2)])
    u, _, vt = np.linalg.svd(Q)
    Q = u @ np.diag([1.0, 1.0, np.linalg.det(u @ vt)]) @ vt
    scale = float(h @ Q[2])
    if scale < 0:
        E, h = -E, -h
        Q[:2] *= -1
        scale = float(h @ Q[2])
    if scale <= 1e-8 or np.linalg.norm(h - scale * Q[2]) > 1e-3 * max(1.0, scale):
        raise ValueError("Inconsistent generalized scale")
    return Similarity(Q, scale, np.array([-E[2] @ Q[1], E[2] @ Q[0], 0.0]))


def _add(*polys):
    out = {}
    for p in polys:
        for m, v in p.items():
            out[m] = out.get(m, 0.0) + v
    return out


def _mul(a, b):
    out = {}
    for x, u in a.items():
        for y, v in b.items():
            m = tuple(i + j for i, j in zip(x, y))
            out[m] = out.get(m, 0.0) + u * v
    return out


def _scale(p, a):
    return {m: a * v for m, v in p.items()}


@lru_cache(None)
def _monomials(degree):
    return tuple(
        sorted(
            (m for m in product(range(degree + 1), repeat=5) if sum(m) <= degree),
            key=lambda m: (sum(m), m),
        )
    )


def _constraints(basis):
    # Homogeneous nullspace parameters (a0,...,a4,1), Eq. (41).
    exponents = [tuple(int(i == j) for i in range(5)) for j in range(5)] + [(0,) * 5]
    lin = [{m: v for m, v in zip(exponents, row)} for row in basis]
    E = [lin[i : i + 3] for i in (0, 3, 6)]
    h = lin[9:]
    gram = [
        [_add(*(_mul(E[i][k], E[j][k]) for k in range(3))) for j in range(3)]
        for i in range(3)
    ]
    trace = _add(gram[0][0], gram[1][1])
    eq = [
        _add(
            _scale(_add(*(_mul(gram[i][k], E[k][j]) for k in range(2))), 2.0),
            _scale(_mul(trace, E[i][j]), -1.0),
        )
        for i in range(3)
        for j in range(3)
    ]
    det = _add(
        *(
            _scale(_mul(E[0][a], _mul(E[1][b], E[2][c])), sign)
            for a, b, c, sign in (
                (0, 1, 2, 1),
                (1, 2, 0, 1),
                (2, 0, 1, 1),
                (2, 1, 0, -1),
                (1, 0, 2, -1),
                (0, 2, 1, -1),
            )
        )
    )
    eq += [det, gram[0][1], _add(gram[0][0], _scale(gram[1][1], -1.0))]
    eq += [_add(*(_mul(E[i][j], h[j]) for j in range(3))) for i in range(3)]
    return eq


def _action_roots(basis, degree=5):
    equations = _constraints(basis)
    monomials = _monomials(degree)
    index = {m: i for i, m in enumerate(monomials)}
    rows = []
    for p in equations:
        d = max(sum(m) for m in p)
        norm = np.linalg.norm(list(p.values()))
        if norm < 1e-14:
            continue
        for shift in _monomials(degree - d):
            row = np.zeros(len(monomials))
            for m, v in p.items():
                row[index[tuple(x + y for x, y in zip(m, shift))]] = v / norm
            rows.append(row)
    A = np.array(rows)
    _, singular, vt = np.linalg.svd(A, full_matrices=False)
    nullity = int(np.sum(singular < singular[0] * 1e-9))
    if nullity != 16:
        raise ValueError(f"Degenerate polynomial quotient: {nullity} roots")
    N = vt[-16:].T
    low = [i for i, m in enumerate(monomials) if sum(m) < degree]
    _, _, permutation = qr(N[low].T, pivoting=True, mode="economic")
    base = [low[i] for i in permutation[:16]]
    B = N[base]
    if np.linalg.cond(B) > 1e10:
        raise ValueError("Ill-conditioned monomial basis")
    actions = []
    for k in range(5):
        target = [
            index[tuple(v + int(j == k) for j, v in enumerate(monomials[i]))]
            for i in base
        ]
        actions.append(np.linalg.solve(B, N[target]))
    _, vectors = np.linalg.eig(actions[0])
    roots = []
    for j in range(16):
        v = vectors[:, j]
        root = np.array([np.vdot(v, M @ v) / np.vdot(v, v) for M in actions])
        if np.max(np.abs(root.imag)) > 1e-5:
            continue
        root = root.real
        if max(
            np.linalg.norm(M @ v - root[k] * v) for k, M in enumerate(actions)
        ) > 1e-4 * max(1.0, np.linalg.norm(root)):
            continue
        roots.append(root)
    return roots


def six_point(centers, bearings, xy):
    """All numerically verified real solutions of the six-ray equations."""
    if (
        np.shape(centers) != (6, 3)
        or np.shape(bearings) != (6, 3)
        or np.shape(xy) != (6, 2)
    ):
        raise ValueError("Six rays and six orthographic correspondences required")
    if not all(np.isfinite(x).all() for x in (centers, bearings, xy)):
        raise ValueError("Nonfinite observations")
    c0, y0 = centers.mean(0), xy.mean(0)
    cs = float(np.sqrt(np.mean(np.sum((centers - c0) ** 2, axis=1))))
    ys = float(np.sqrt(np.mean(np.sum((xy - y0) ** 2, axis=1))))
    if min(cs, ys) < 1e-8:
        raise ValueError("Central or coincident generalized sample")
    c, y = (centers - c0) / cs, (xy - y0) / ys
    d = bearings / np.linalg.norm(bearings, axis=1, keepdims=True)
    A = generalized_design(c, d, y)
    _, singular, vt = np.linalg.svd(A, full_matrices=True)
    if singular[-1] < singular[0] * 1e-10:
        raise ValueError("Rank-deficient six-ray sample")
    basis = vt[6:].T
    models = []
    for root in _action_roots(basis):
        v = basis @ np.r_[root, 1.0]
        try:
            model = _decode(v[:9].reshape(3, 3), v[9:])
        except ValueError:
            continue
        errors, _ = ray_errors(model, c, d, y)
        if np.max(np.abs(errors)) > 1e-4:
            continue
        model.scale *= ys / cs
        model.t = np.r_[y0 + ys * model.t[:2] - (model.scale * model.Q @ c0)[:2], 0.0]
        if not any(
            np.linalg.norm(model.Q - q.Q) < 1e-5 and abs(model.scale - q.scale) < 1e-5
            for q in models
        ):
            models.append(model)
    if not models:
        raise ValueError("No real consistent generalized solution")
    return models


def refine(model, centers, bearings, xy, *, robust_scale=2.0, max_nfev=80):
    def unpack(x):
        return Similarity(
            Rotation.from_rotvec(x[:3]).as_matrix() @ model.Q,
            model.scale * np.exp(x[3]),
            model.t + np.r_[x[4:6], 0.0],
        )

    def residual(x):
        e, _ = ray_errors(unpack(x), centers, bearings, xy)
        return np.clip(e, -1e6, 1e6)

    before = residual(np.zeros(6))
    fit = least_squares(
        residual,
        np.zeros(6),
        bounds=(
            np.r_[[-np.inf] * 3, -8.0, [-np.inf] * 2],
            np.r_[[np.inf] * 3, 8.0, [np.inf] * 2],
        ),
        loss="huber",
        f_scale=robust_scale,
        max_nfev=max_nfev,
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
    )
    # On short, flat clips the similarity scale is weakly observed and the
    # polish creeps for thousands of evaluations without meeting 1e-9
    # tolerances. Exhausting the budget is not divergence: the RANSAC model is
    # valid and the robust cost has not increased. Only a non-finite state or an
    # increased cost is a failure (the same rule the Mao graph applies).
    if not np.isfinite(fit.x).all():
        raise ValueError("Generalized refinement failed")
    if fit.cost > _huber_cost(before, robust_scale) + 1e-9 * max(
        1.0, _huber_cost(before, robust_scale)
    ):
        raise ValueError("Generalized refinement increased the robust cost")
    return unpack(fit.x)


def _huber_cost(r, scale):
    z = (r / scale) ** 2
    return float(0.5 * scale**2 * np.sum(np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0)))


def register(centers, bearings, xy, *, threshold_m=3.0, max_trials=256, seed=160):
    """Six-point RANSAC followed by fixed-correspondence ray-line refinement.

    The metric gate/trial budget are declared benchmark parameters; the paper
    does not specify them for its SfM application. All input rays are scored.
    """
    centers, bearings, xy = [np.asarray(x, float) for x in (centers, bearings, xy)]
    n = len(xy)
    if (
        centers.shape != (n, 3)
        or bearings.shape != (n, 3)
        or xy.shape != (n, 2)
        or n < 6
    ):
        raise ValueError("Insufficient or inconsistent generalized correspondences")
    if not all(np.isfinite(x).all() for x in (centers, bearings, xy)) or np.any(
        np.linalg.norm(bearings, axis=1) < 1e-8
    ):
        raise ValueError("Nonfinite or zero input ray")
    if threshold_m <= 0 or max_trials < 1:
        raise ValueError("Invalid RANSAC configuration")
    rng = np.random.default_rng(seed)
    best = None
    failures = 0
    budget = max_trials
    attempted = 0
    for trial in range(max_trials):
        if trial >= budget:
            break
        attempted += 1
        ids = rng.choice(n, 6, replace=False)
        try:
            candidates = six_point(centers[ids], bearings[ids], xy[ids])
        except (ValueError, np.linalg.LinAlgError):
            failures += 1
            continue
        for model in candidates:
            e, depth = ray_errors(model, centers, bearings, xy)
            mask = (np.abs(e) <= threshold_m) & (depth > 0)
            key = (
                int(mask.sum()),
                -float(np.sum(np.minimum(np.abs(e), threshold_m) ** 2)),
            )
            if best is None or key > best[0]:
                best = key, model, mask
                probability = (mask.mean()) ** 6
                if probability > 0:
                    # log(1-p) rounds to zero for a tiny consensus probability.
                    # Such a hypothesis must retain the full budget, not raise
                    # on conversion of an infinite trial count to an integer.
                    log_failure = np.log1p(-probability) if probability < 1 else -np.inf
                    required = np.log(0.001) / log_failure
                    if required < budget:
                        budget = min(budget, max(16, int(np.ceil(required))))
    if best is None or best[0][0] < 6:
        raise ValueError("No generalized registration consensus")
    _, model, mask = best
    model = refine(model, centers[mask], bearings[mask], xy[mask])
    e, depth = ray_errors(model, centers, bearings, xy)
    mask = (np.abs(e) <= threshold_m) & (depth > 0)
    if mask.sum() < 6:
        raise ValueError("Generalized refinement lost support")
    return (
        model,
        mask,
        dict(
            trials=attempted,
            solver_failures=failures,
            inliers=int(mask.sum()),
            observations=n,
            threshold_m=threshold_m,
            scale=model.scale,
            translation_z="unobservable; gauge fixed to zero",
        ),
    )
