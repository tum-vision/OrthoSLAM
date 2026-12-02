"""Georeference metric ORB-SLAM3 poses using their first available image."""

from contextlib import closing
import json
from pathlib import Path

import cv2
import numpy as np

from baselines.shared.align import align_first
from orthoslam.geometry import hom
from orthoslam.input import load_prior, pose_fields
from orthoslam.matching import FlexGlueTurbo, crop_from_estimate, estimate_crop

from .map_pose import first_pose
from .prior import propagate


def crop_centers(prior, bounds, footprint):
    """Cover the prior's search region with overlapping crops of fixed size."""
    center, yaw, half_width, half_height = footprint
    c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
    extent = np.array(
        [c * half_width + s * half_height, s * half_width + c * half_height]
    )
    support_lo = np.asarray(bounds[:2]) - (center - prior.xy) - extent
    support_hi = np.asarray(bounds[2:]) - (center - prior.xy) + extent
    lo = np.maximum(support_lo, prior.xy - prior.radius)
    hi = np.minimum(support_hi, prior.xy + prior.radius)
    if np.any(lo > hi):
        return []

    spacing = min(40.0, max(1.0, min(half_width, half_height)))
    axes = [
        np.linspace(a, b, max(1, int(np.ceil((b - a) / spacing)) + 1))
        for a, b in zip(lo, hi)
    ]
    centers = [np.array([x, y]) for x in axes[0] for y in axes[1]]
    nominal = np.clip(prior.xy, lo, hi)
    if not any(np.allclose(nominal, xy, atol=1e-6, rtol=0) for xy in centers):
        centers.append(nominal)
    centers.sort(key=lambda xy: float(np.linalg.norm(xy - prior.xy)))
    return centers


def match_crop(matcher, image, crop, affine, seed):
    matcher.torch.manual_seed(seed)
    uv, pixels, confidence = matcher(image, crop, n=5000)
    keep = np.isfinite(confidence) & (confidence > 0.5)
    uv, xy = uv[keep], hom(pixels[keep]) @ affine.T
    if len(uv) > 4096:
        indices = np.linspace(0, len(uv) - 1, 4096, dtype=int)
        uv, xy = uv[indices], xy[indices]
    return uv, xy


def register(scene, dataset, start, trajectory, checkpoint=None):
    """Search the DOP around the propagated prior and apply one unit-scale transform."""
    config = Path(__file__).resolve().parents[2] / "configs/orbslam3_map_priors.json"
    spec = json.loads(config.read_text()).get(dataset, {}).get(scene.root.name)
    multifly = dataset == "MultiFly" and spec is not None
    if multifly:
        prior_frame = 50
    elif dataset in ("MovingDrone", "UAVScenes"):
        prior_frame = int(scene.stream.frames[0])
    else:
        prior_frame = start

    finite = np.isfinite(trajectory["C"]).all(axis=1) & np.isfinite(
        trajectory["R"]
    ).all(axis=(1, 2))
    keep = finite & (trajectory["frames"] >= max(start, prior_frame))
    placed = {key: trajectory[key][keep] for key in ("frames", "C", "R")}
    if not len(placed["frames"]):
        return placed, {"status": "no_metric_poses"}

    alt_map = None
    xy_offset = np.zeros(2)
    benchmark = json.loads((scene.root / "benchmark.json").read_text())

    # The MultiFly benchmark aligns against the same orthophoto crop as retrieval.
    if multifly:
        prior_R, prior_xy, agl = pose_fields(spec["R"], spec["xy"], spec["agl"])
        tilt = np.asarray(spec["tilt"])
        alt_map = json.loads((scene.root / "startup.json").read_text())
        map_origin = np.asarray(spec["tile_origin_xy"])
        xy_offset = np.asarray(alt_map["reference_xy_offset"]) - map_origin
    else:
        prior_R, prior_xy, agl = load_prior(scene.root / "prior.json")
        tilt = spec["tilt"] if spec is not None else benchmark.get("initial_tilt")
        tilt = (
            scene.stream.gravity_attitude(prior_frame)
            if tilt is None
            else np.asarray(tilt)
        )

    first = int(placed["frames"][0])
    prior = propagate(scene.stream, placed, prior_frame, prior_R, prior_xy, tilt)
    agl = float(np.clip(agl + prior.dz, 0.5 * agl, 3.0 * agl))
    K, size = scene.K, scene.size
    params = {"margin": 1.4, "out_w": 640, "pad_m": 20.0}
    footprint = estimate_crop(
        K, prior.R, prior.xy, agl, size, params["margin"], params["pad_m"]
    )

    with closing(
        scene.images(
            kind="any",
            year=2025 if dataset == "MovingDrone" else None,
            include_map=alt_map is None,
            map_type=cv2.CV_32FC1,
        )
    ) as images:
        if alt_map is not None:
            images.load_orthophoto(
                scene.root / alt_map["map"],
                np.asarray(alt_map["bounds"]) + np.tile(map_origin, 2),
                alt_map["gsd"],
                sha256=alt_map["map_sha256"],
            )
        bounds = (images.left, images.bottom, images.right, images.top)
        centers = crop_centers(prior, bounds, footprint)
        best = None
        if centers:
            image = images.frame(first)
            matcher = FlexGlueTurbo(checkpoint=checkpoint)
            for index, center in enumerate(centers):
                crop, affine = crop_from_estimate(
                    images, K, prior.R, center, agl, size, **params
                )
                seed = 160 + index
                uv, xy = match_crop(matcher, image, crop, affine, seed)
                candidate = first_pose(
                    K, uv, xy, prior.R, prior.tilt_sigma, prior.heading_sigma, seed
                )
                if candidate is not None:
                    rank = (candidate.inliers, -candidate.cost, -index)
                    if best is None or rank > best[0]:
                        best = (rank, index, candidate)

    receipt = {
        "status": "no_map_pose",
        "first_metric_frame": first,
        "candidate_crops": len(centers),
    }
    if best is None:
        return {key: array[:0] for key, array in placed.items()}, receipt

    _, index, pose = best
    centers, rotations = align_first(
        placed["C"], placed["R"], np.r_[pose.xy, prior.dz], pose.R
    )
    centers[:, :2] += xy_offset
    centers[:, 2] += benchmark["offset"][2]
    receipt.update(status="finished", selected_crop=index, inliers=pose.inliers)
    return {"frames": placed["frames"], "C": centers, "R": rotations}, receipt
