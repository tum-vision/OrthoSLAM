"""Georeference a local trajectory using map poses or point correspondences."""

import cv2
import numpy as np

from orthoslam.input import load_arrays, load_prior


def align_first(centers, rotations, center, rotation):
    transform = rotation @ rotations[0].T
    return (centers - centers[0]) @ transform.T + center, transform @ rotations


def align_segments(frames, centers, rotations, anchors):
    """Align segments by first-anchor orientation and two-anchor distance."""
    lookup = {int(frame): index for index, frame in enumerate(frames)}
    keys = sorted(set(anchors).intersection(lookup))
    if len(keys) < 2:
        raise ValueError("At least two map anchors must intersect the trajectory")
    output_centers = np.empty_like(centers)
    output_rotations = np.empty_like(rotations)
    for index, (a, b) in enumerate(zip(keys, keys[1:])):
        i, j = lookup[a], lookup[b]
        center, rotation = anchors[a]
        transform = rotation @ rotations[i].T
        local_distance = np.linalg.norm(centers[j] - centers[i])
        map_distance = np.linalg.norm(anchors[b][0] - center)
        scale = (
            map_distance / local_distance
            if local_distance > 1e-6 and map_distance > 1e-4
            else 1.0
        )
        lo = 0 if index == 0 else i
        hi = len(frames) if index == len(keys) - 2 else j
        output_centers[lo:hi] = (
            scale * (centers[lo:hi] - centers[i]) @ transform.T + center
        )
        output_rotations[lo:hi] = transform @ rotations[lo:hi]
    return output_centers, output_rotations


def similarity(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source = source - source_mean
    target = target - target_mean
    U, singular, Vt = np.linalg.svd(target.T @ source)
    sign = np.sign(np.linalg.det(U @ Vt))
    rotation = U @ np.diag([1.0, 1.0, sign]) @ Vt
    scale = (singular @ [1.0, 1.0, sign]) / (source**2).sum()
    return scale, rotation, target_mean - scale * rotation @ source_mean


def fit_gcp(points, xy, surface, seed=0):
    """Estimate a similarity from corresponding model and DSM points."""
    height = surface(xy[:, 0], xy[:, 1])
    valid = np.isfinite(height)
    source = points[valid]
    target = np.c_[xy[valid], height[valid]]
    if len(source) < 30:
        raise ValueError("Fewer than 30 valid DSM correspondences")
    best = np.zeros(len(source), dtype=bool)
    rng = np.random.default_rng(seed)
    for _ in range(2000):
        index = rng.choice(len(source), 3, replace=False)
        if np.linalg.matrix_rank(source[index] - source[index[0]]) < 2:
            continue
        s, R, t = similarity(source[index], target[index])
        inliers = np.linalg.norm(s * source @ R.T + t - target, axis=1) < 1.5
        if inliers.sum() > best.sum():
            best = inliers
    for _ in range(3):
        if best.sum() < 30:
            raise ValueError("Fewer than 30 inliers in DSM alignment")
        s, R, t = similarity(source[best], target[best])
        best = np.linalg.norm(s * source @ R.T + t - target, axis=1) < 1.5
    if best.sum() < 30:
        raise ValueError("Fewer than 30 inliers in DSM alignment")
    return s, R, t


def camera_reference(scene, frame, dataset):
    prior = load_prior(scene.root / "prior.json")
    reference = load_arrays(scene.root / "reference.npz")
    if dataset == "MultiFly" and frame != scene.stream.frames[0]:
        rng = np.random.default_rng(0)
        yaw = np.radians(rng.normal(0, 10))
        rotation = cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0] @ reference["R"][frame]
        prior = rotation, reference["C"][frame, :2] + rng.normal(0, 10, 2), prior[2]
    elevation = float(reference["C"][frame, 2])
    return prior, elevation
