"""Verify DINOv2 map candidates with RoMa v2 matches and a homography."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .index import Candidate


@dataclass
class Verified:
    candidate: Candidate
    rotation_deg: float
    H: np.ndarray | None  # frame pixel -> DOP pixel
    inliers: int
    n_matches: int
    mean_certainty: float

    @property
    def inlier_ratio(self):
        return self.inliers / max(self.n_matches, 1)


def scale_matrix(sx, sy):
    """Pixel-centre convention: u' + 0.5 = s (u + 0.5)."""
    return np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])


def rotate_frame(frame, angle_deg, max_side):
    """Frame scaled to max_side and rotated counter-clockwise on an enlarged canvas that keeps every pixel.

    Returns (image, M), M: frame pixel -> image pixel (3 x 3).
    """
    h, w = frame.shape[:2]
    s = min(1.0, max_side / max(w, h))
    size = (round(w * s), round(h * s))
    small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if s < 1 else frame
    S = scale_matrix(size[0] / w, size[1] / h)
    c, sn = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    cw = int(np.ceil(size[0] * abs(c) + size[1] * abs(sn)))
    ch = int(np.ceil(size[0] * abs(sn) + size[1] * abs(c)))
    A = cv2.getRotationMatrix2D(
        ((size[0] - 1) / 2, (size[1] - 1) / 2), float(angle_deg), 1.0
    )
    A[:, 2] += [(cw - size[0]) / 2, (ch - size[1]) / 2]
    return cv2.warpAffine(small, A, (cw, ch), flags=cv2.INTER_LINEAR), np.vstack(
        [A, [0, 0, 1]]
    ) @ S


def tile_crop(dop, tile, enlarge, out_px):
    """DOP crop around a tile, enlarged and clipped to the DOP. Returns (image, T), T: crop pixel -> DOP pixel."""
    x, y, s = tile
    H, W = dop.shape[:2]
    half = 0.5 * s * enlarge
    cx, cy = x + 0.5 * s, y + 0.5 * s
    x0, x1 = max(0, int(cx - half)), min(W, int(np.ceil(cx + half)))
    y0, y1 = max(0, int(cy - half)), min(H, int(np.ceil(cy + half)))
    f = out_px / max(x1 - x0, y1 - y0)
    size = (max(1, round((x1 - x0) * f)), max(1, round((y1 - y0) * f)))
    crop = cv2.resize(dop[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA)
    down = scale_matrix(size[0] / (x1 - x0), size[1] / (y1 - y0))
    return crop, np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ np.linalg.inv(down)


def apply_h(H, pts):
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:3]


def valid_homography(H, wh):
    """The frame must map to a convex quadrilateral of the same orientation, in front of the plane."""
    w, h = wh
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    wz = (np.c_[corners, np.ones(4)] @ H.T)[:, 2]
    if not np.isfinite(H).all() or (wz <= 0).any() and (wz >= 0).any():
        return False
    q = apply_h(H, corners)
    e = np.roll(q, -1, axis=0) - q
    cross = (
        e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
    )
    return bool((cross > 0).all())


def verify_rotation(frame, dop, cand, angle, matcher, cfg):
    img, M = rotate_frame(frame, angle, cfg.frame_px)
    crop, T = tile_crop(dop, cand.tile, cfg.verify_enlarge, cfg.verify_crop_px)
    pa, pb, conf = matcher(img, crop, cfg.n_matches)
    h, w = frame.shape[:2]
    if len(pa):
        back = apply_h(
            np.linalg.inv(M), pa
        )  # the rotation canvas corners hold no frame pixels
        keep = (back >= 0).all(1) & (back < [w, h]).all(1) & (conf >= cfg.min_certainty)
        pa, pb, conf = pa[keep], pb[keep], conf[keep]
    out = Verified(
        cand, angle, None, 0, len(pa), float(conf.mean()) if len(conf) else 0.0
    )
    if len(pa) < 8:
        return out
    cv2.setRNGSeed(cfg.seed)
    H, mask = cv2.findHomography(
        pa,
        pb,
        cv2.USAC_MAGSAC,
        cfg.ransac_px,
        maxIters=cfg.ransac_iters,
        confidence=0.999,
    )
    if H is None or mask is None:
        return out
    H_full = T @ H @ M
    if not valid_homography(H_full, (w, h)):
        return out
    inl = mask.ravel().astype(bool)
    out.H, out.inliers = H_full, int(inl.sum())
    return out


def nms(candidates, iou, k):
    """Greedy suppression of overlapping tiles, which would otherwise spend the verification budget on one place."""
    kept = []
    for c in candidates:
        x, y, s = c.tile
        for o in kept:
            ox, oy, os_ = o.tile
            w = min(x + s, ox + os_) - max(x, ox)
            h = min(y + s, oy + os_) - max(y, oy)
            inter = max(w, 0) * max(h, 0)
            if inter / (s * s + os_ * os_ - inter) > iou:
                break
        else:
            kept.append(c)
            if len(kept) == k:
                break
    return kept


def verify_candidates(frame, dop, candidates, matcher, cfg):
    """Rank the candidate homographies by inliers, then mean certainty."""
    results = []
    for candidate in nms(candidates, cfg.nms_iou, cfg.verify_k):
        result = verify_rotation(
            frame, dop, candidate, candidate.rotation_deg % 360, matcher, cfg
        )
        results.append(result)
    return sorted(results, key=lambda v: (-v.inliers, -v.mean_certainty))
