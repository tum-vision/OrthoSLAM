"""Pose errors on the benchmark frame grid and common height reference."""

from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def score(prediction, reference, start, end, stream="causal", offset=(0.0, 0.0, 0.0)):
    frames = np.asarray(prediction["frames"], dtype=int)
    if frames.ndim != 1 or len(np.unique(frames)) != len(frames) or end <= start:
        raise ValueError("Expected unique frame IDs and a nonempty scoring interval")
    prefix = "causal_" if stream == "causal" and "causal_C" in prediction else ""
    centers = prediction[prefix + "C"]
    rotations = prediction[prefix + "R"]
    if centers.shape != (len(frames), 3) or rotations.shape != (len(frames), 3, 3):
        raise ValueError(
            "Trajectory arrays must have one center and rotation per frame"
        )
    gt_centers, gt_rotations = reference["C"], reference["R"]
    if start < 0 or end > len(gt_centers) or len(gt_rotations) != len(gt_centers):
        raise ValueError("Scoring interval outside reference trajectory")
    placed = (
        (frames >= start)
        & (frames < end)
        & np.isfinite(centers).all(axis=1)
        & np.isfinite(rotations).all(axis=(1, 2))
    )
    frames = frames[placed]
    delta = centers[placed] + offset - gt_centers[frames]
    distance = np.linalg.norm(delta, axis=1)
    relative_rotation = rotations[placed].transpose(0, 2, 1) @ gt_rotations[frames]
    angle = (
        np.degrees(Rotation.from_matrix(relative_rotation).magnitude())
        if len(frames)
        else np.empty(0)
    )
    n = end - start
    coverage = 100 * len(frames) / n
    ate = float(np.sqrt(np.mean(distance**2))) if len(frames) else None
    return dict(
        requested=n,
        placed=len(frames),
        coverage_percent=coverage,
        xy_m=float(np.median(np.linalg.norm(delta[:, :2], axis=1)))
        if len(frames)
        else None,
        ate_m=ate,
        r_at_5_percent=100 * float(np.count_nonzero((distance < 5) & (angle < 5))) / n,
        auc_at_10_percent=100 * float(np.maximum(1 - distance / 10, 0).sum()) / n,
        success=coverage >= 80 and ate is not None and ate <= 100,
    )


def aggregate(scores):
    if not scores:
        raise ValueError("Cannot aggregate an empty dataset")
    successes = [row for row in scores if row["success"]]
    return dict(
        flights=len(scores),
        successful=len(successes),
        **{
            key: mean(row[key] for row in successes) if successes else None
            for key in ("xy_m", "ate_m")
        },
        **{
            key: mean(row[key] for row in scores)
            for key in ("coverage_percent", "r_at_5_percent", "auc_at_10_percent")
        },
    )


def initialization_score(prediction, reference, start, end, video_time, offset):
    """Find the first causal pose within 5 m horizontally and 5 degrees."""
    frames = np.asarray(prediction["frames"], dtype=int)
    centers = prediction.get("causal_C", prediction["C"])
    rotations = prediction.get("causal_R", prediction["R"])
    use = (frames >= start) & (frames < end)
    use &= np.isfinite(centers).all(axis=1) & np.isfinite(rotations).all(axis=(1, 2))
    frames = frames[use]
    xy = np.linalg.norm(
        centers[use, :2] + np.asarray(offset)[:2] - reference["C"][frames, :2], axis=1
    )
    angle = np.empty(0)
    if len(frames):
        relative = rotations[use].transpose(0, 2, 1) @ reference["R"][frames]
        angle = np.degrees(Rotation.from_matrix(relative).magnitude())
    candidates = frames[(xy < 5) & (angle < 5)]
    first = int(candidates.min()) if len(candidates) else None
    elapsed = video_time(first) - video_time(start) if first is not None else None
    return dict(
        initialized_within_5s=elapsed is not None and elapsed <= 5.0,
        first_correct_frame=first,
        first_correct_video_time_s=elapsed,
    )


def interpolate(prediction, start, end, max_gap=None, timestamps=None):
    """Fill valid intervals between offline pose samples."""
    frames, centers, rotations = (prediction[k] for k in ("frames", "C", "R"))
    if np.any(np.diff(frames) <= 0):
        raise ValueError("Offline sample frames must increase")
    clock = (
        np.arange(max(end, int(frames[-1]) + 1))
        if timestamps is None and len(frames)
        else timestamps
    )
    if not len(frames):
        return prediction
    valid = np.isfinite(centers).all(axis=1) & np.isfinite(rotations).all(axis=(1, 2))
    result = {
        int(f): (C, R)
        for f, C, R in zip(frames[valid], centers[valid], rotations[valid])
        if start <= f < end
    }
    for left in np.flatnonzero(valid[:-1] & valid[1:]):
        a, b = frames[left : left + 2]
        if max_gap is not None and b - a > max_gap:
            continue
        grid = np.arange(max(start, a + 1), min(end, b))
        if not len(grid):
            continue
        weight = (clock[grid] - clock[a]) / (clock[b] - clock[a])
        C = centers[left] + weight[:, None] * (centers[left + 1] - centers[left])
        R = Slerp(clock[[a, b]], Rotation.from_matrix(rotations[left : left + 2]))(
            clock[grid]
        ).as_matrix()
        result.update(zip(grid, zip(C, R)))
    output_frames = np.array(sorted(result), dtype=int)
    return dict(
        frames=output_frames,
        C=np.array([result[f][0] for f in output_frames]).reshape(-1, 3),
        R=np.array([result[f][1] for f in output_frames]).reshape(-1, 3, 3),
    )
