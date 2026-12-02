"""Estimate map alignment from image and orthophoto correspondences."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PX = 0.25
SEED = 0


def render(W, rgb, lo, hi, px=PX, fill=2):
    """Highest point per pixel of world-placed points W inside [lo, hi] (xy); returns image and point index."""
    sel = np.flatnonzero(np.all((W[:, :2] >= lo) & (W[:, :2] < hi), 1))
    w, h = np.ceil((hi - lo) / px).astype(int)
    idx = np.full((h, w), -1, int)
    if len(sel):
        ij = np.minimum(np.floor((W[sel, :2] - lo) / px).astype(int), [w - 1, h - 1])
        o = np.argsort(W[sel, 2])
        idx[h - 1 - ij[o, 1], ij[o, 0]] = sel[o]
    for _ in range(fill):
        e = idx < 0
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            sh = np.roll(idx, (dr, dc), (0, 1))
            take = e & (idx < 0) & (sh >= 0)
            idx[take] = sh[take]
    img = np.where((idx >= 0)[..., None], rgb[np.maximum(idx, 0)], 0).astype(np.uint8)
    return img, idx


def dop_window(dop, lo, hi, px=PX):
    w, h = np.ceil((hi - lo) / px).astype(int)
    xs = lo[0] + (np.arange(w) + 0.5) * px
    ys = hi[1] - (np.arange(h) + 0.5) * px
    col = ((xs - dop.left) / dop.gsd - 0.5).astype(np.float32)
    row = ((dop.top - ys) / dop.gsd - 0.5).astype(np.float32)
    Cc, Rr = np.meshgrid(col, row)
    sm = (
        cv2.GaussianBlur(dop.dop, (0, 0), 0.5 * px / dop.gsd)
        if px > 1.5 * dop.gsd
        else dop.dop
    )
    return cv2.remap(sm, Cc, Rr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def ortho_similarity(X, xy):
    """Least squares xy = A X + t with A = s R[:2], projected onto a scaled rotation. Returns s, R (3x3), t (2)."""
    Xm, ym = X.mean(0), xy.mean(0)
    A = np.linalg.lstsq(X - Xm, xy - ym, rcond=None)[0].T  # 2 x 3
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    s = S.mean()
    R2 = U @ Vt
    R = np.vstack([R2, np.cross(R2[0], R2[1])])
    return s, R, ym - s * R[:2] @ Xm


def ransac(X, xy, thr, iters=2000):
    rng = np.random.default_rng(SEED)
    best = np.zeros(len(X), bool)
    for _ in range(iters):
        i = rng.choice(len(X), 4, replace=False)
        try:
            s, R, t = ortho_similarity(X[i], xy[i])
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(s * X @ R[:2].T + t - xy, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 4:
        return None, best
    for _ in range(3):  # least-squares refits on the consensus set
        s, R, t = ortho_similarity(X[best], xy[best])
        best = np.linalg.norm(s * X @ R[:2].T + t - xy, axis=1) < thr
    return (s, R, t), best


def correspondences(matcher, img, idx, D, lo, hi, px=PX, n=5000, min_conf=0.5):
    """RoMa matches render -> DOP window; returns model-point indices and DOP world XY."""
    if (idx >= 0).mean() < 0.02:
        return np.zeros(0, int), np.zeros((0, 2))
    ka, kb, conf = matcher(img, D, n=n)
    ia = np.round(ka).astype(int)
    ok = (
        (conf > min_conf)
        & (ia[:, 0] >= 0)
        & (ia[:, 1] >= 0)
        & (ia[:, 0] < idx.shape[1])
        & (ia[:, 1] < idx.shape[0])
    )
    pid = np.full(len(ka), -1)
    pid[ok] = idx[ia[ok, 1], ia[ok, 0]]
    ok &= pid >= 0
    xy = np.c_[lo[0] + (kb[ok, 0] + 0.5) * px, hi[1] - (kb[ok, 1] + 0.5) * px]
    return pid[ok], xy


def yaw_similarity(X, xy, first_attitude):
    """Fit scale, map yaw and XY with the first-frame camera tilt fixed."""
    projected = X @ first_attitude[:2].T
    mx, my = projected.mean(0), xy.mean(0)
    a, b = projected - mx, xy - my
    U, singular, Vt = np.linalg.svd(b.T @ a / len(X))
    reflection = np.diag([1.0, np.sign(np.linalg.det(U @ Vt))])
    yaw2 = U @ reflection @ Vt
    scale = np.trace(np.diag(singular) @ reflection) / np.mean(np.sum(a * a, axis=1))
    yaw3 = np.eye(3)
    yaw3[:2, :2] = yaw2
    rotation = yaw3 @ first_attitude
    return scale, rotation, my - scale * yaw2 @ mx


def ransac_fixed_tilt(X, xy, thr, first_attitude, iters=2000):
    rng = np.random.default_rng(SEED)
    best = np.zeros(len(X), bool)
    for _ in range(iters):
        i = rng.choice(len(X), 4, replace=False)
        try:
            s, R, t = yaw_similarity(X[i], xy[i], first_attitude)
        except np.linalg.LinAlgError:
            continue
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(s * X @ R[:2].T + t - xy, axis=1) < thr
        if inl.sum() > best.sum():
            best = inl
    if best.sum() < 4:
        return None, best
    for _ in range(3):  # least-squares refits on the consensus set
        s, R, t = yaw_similarity(X[best], xy[best], first_attitude)
        best = np.linalg.norm(s * X @ R[:2].T + t - xy, axis=1) < thr
    return (s, R, t), best


def fit_dop(X, xy, threshold, prior_R):
    """Robust similarity hypotheses, then optimize the actual XY objective."""
    if len(X) < 30:
        return None, np.zeros(len(X), bool)
    candidates = []
    for fit in (
        lambda: ransac(X, xy, threshold),
        lambda: ransac_fixed_tilt(X, xy, threshold, prior_R),
    ):
        try:
            model, inliers = fit()
            if model is not None and inliers.sum() >= 4:
                candidates.append((model, inliers))
        except (ValueError, np.linalg.LinAlgError):
            pass
    if not candidates:
        return None, np.zeros(len(X), bool)

    def rank(candidate):
        (s, r, t), mask = candidate
        error = np.linalg.norm(s * X[mask] @ r[:2].T + t - xy[mask], axis=1)
        return int(mask.sum()), -float(np.median(error))

    model, inliers = max(candidates, key=rank)
    for _ in range(3):
        if inliers.sum() < 4:
            break
        s, R, t = model
        centre = X[inliers].mean(0)
        Q = X[inliers] - centre
        Y = xy[inliers]
        offset = s * R[:2] @ centre + t

        def unpack(v):
            return np.exp(v[0]), Rotation.from_rotvec(v[1:4]).as_matrix() @ R, v[4:6]

        def residual(v):
            sn, rn, tn = unpack(v)
            return (sn * Q @ rn[:2].T + tn - Y).ravel()

        sol = least_squares(
            residual,
            np.r_[np.log(s), np.zeros(3), offset],
            max_nfev=100,
            bounds=(
                np.r_[-20, [-np.pi] * 3, [-np.inf] * 2],
                np.r_[20, [np.pi] * 3, [np.inf] * 2],
            ),
            x_scale="jac",
        )
        sn, rn, tn = unpack(sol.x)
        candidate = (float(sn), rn, tn - sn * rn[:2] @ centre)
        mask = np.linalg.norm(sn * X @ rn[:2].T + candidate[2] - xy, axis=1) < threshold
        if mask.sum() < inliers.sum():
            break
        model, inliers = candidate, mask
    return model, inliers


def tiles(lo, hi):
    lo, hi = lo - 40.0, hi + 40.0
    count = np.clip(np.ceil((hi - lo) / 200).astype(int), 1, 6)
    edges = [np.linspace(lo[i], hi[i], count[i] + 1) for i in range(2)]
    for i in range(count[0]):
        for j in range(count[1]):
            yield (
                np.array([edges[0][i], edges[1][j]]) - 20,
                np.array([edges[0][i + 1], edges[1][j + 1]]) + 20,
            )


def align_render(trajectory, cloud, image_size, images, prior, elevation, matcher):
    """Match a full overhead render and refine the fit on smaller map crops."""
    C, R = trajectory["C"], trajectory["R"]
    K = trajectory["K"] if trajectory["K"].ndim == 2 else trajectory["K"][0]
    xy_prior, agl = prior[1:]
    R_prior = prior[0] @ R[0].T
    ids = np.random.default_rng(0).choice(
        len(cloud["xyz"]), min(len(cloud["xyz"]), 3_000_000), replace=False
    )
    points, colors = cloud["xyz"][ids].astype(float), cloud["rgb"][ids]
    if len(points) < 1000:
        raise ValueError("Map alignment requires at least 1,000 reconstructed points")
    camera = (points - C[0]) @ R[0]
    hom = camera @ K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = hom[:, :2] / hom[:, 2:3]
    height = (C[0] - points) @ R_prior[2]
    good = (
        (camera[:, 2] > 0)
        & (uv > 0.05 * image_size).all(axis=1)
        & (uv < 0.95 * image_size).all(axis=1)
        & (height > 0)
    )
    if good.sum() < 20:
        raise ValueError("Too few reconstructed points under the first camera")
    scale = agl / np.median(height[good])
    placed = scale * points @ R_prior.T
    placed[:, :2] += xy_prior - scale * R_prior[:2] @ C[0]
    lo, hi = np.percentile(placed[:, :2], [1, 99], axis=0) + np.array([[-20.0], [20.0]])
    if not np.isfinite(placed).all() or max(hi - lo) > 2500:
        raise ValueError(
            "Prior-placed reconstruction lies outside the alignment region"
        )
    spacing = max(PX, max(hi - lo) / 1024)
    hi = lo + np.ceil((hi - lo) / spacing) * spacing
    render_image, index = render(placed, colors, lo, hi, spacing)
    distance = max(30.0, 0.2 * max(hi - lo))
    best, count = None, 29
    for dx in (-distance, 0.0, distance):
        for dy in (-distance, 0.0, distance):
            offset = np.array([dx, dy])
            map_image = dop_window(images, lo + offset, hi + offset, spacing)
            i, xy = correspondences(
                matcher,
                render_image,
                index,
                map_image,
                lo + offset,
                hi + offset,
                spacing,
            )
            fit, inliers = fit_dop(points[i], xy, 5.0, R_prior)
            if fit is not None and inliers.sum() > count:
                best, count = fit, inliers.sum()
    if best is None:
        raise ValueError("No alignment with at least 30 DOP inliers")
    scale, rotation, translation = best
    placed = scale * points @ rotation.T
    placed[:, :2] += translation
    lo, hi = np.percentile(placed[:, :2], [1, 99], axis=0)
    if max(hi - lo) > 2500:
        raise ValueError("Map-aligned model exceeds the alignment region")
    samples, destinations = [], []
    for a, b in tiles(lo, hi):
        image, index = render(placed, colors, a, b)
        if (index >= 0).mean() >= 0.05:
            i, xy = correspondences(
                matcher, image, index, dop_window(images, a, b), a, b, n=3000
            )
            samples.append(points[i])
            destinations.append(xy)
    if not samples:
        raise ValueError("No local crop overlaps the reconstruction")
    samples, destinations = np.concatenate(samples), np.concatenate(destinations)
    fit, inliers = fit_dop(samples, destinations, 1.5, rotation)
    if fit is None or inliers.sum() < 30:
        raise ValueError("No refined alignment with at least 30 DOP inliers")
    scale, rotation, translation = fit
    translation = np.r_[translation, elevation - scale * rotation[2] @ C[0]]
    return (scale, rotation, translation), dict(
        points=samples, xy=destinations, inliers=inliers
    )
