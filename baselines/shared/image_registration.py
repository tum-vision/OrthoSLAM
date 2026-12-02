"""Match reconstructed camera views to the orthophoto and fit a map alignment."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from baselines.shared.dop import fit_dop, ransac_fixed_tilt
from orthoslam.matching import crop_from_estimate


def align_images(
    model,
    trajectory,
    images,
    image_dir,
    prior,
    matcher,
    *,
    dense=None,
    frame_id=None,
    guide=None,
    fixed_tilt=True,
):
    """Match two rounds of prior-guided crops with the initial tilt held fixed."""
    centers, rotations = trajectory["C"], trajectory["R"]
    attitude, origin, height = prior
    tilt = attitude @ rotations[0].T
    height_in_model = (centers[0] - np.median(trajectory["sparse_xyz"], axis=0)) @ tilt[
        2
    ]
    if not np.isfinite(height_in_model) or height_in_model <= 0:
        raise ValueError("The initial camera must lie above the reconstructed points")
    initial_scale = height / height_in_model
    selected = np.unique(
        np.linspace(0, len(centers) - 1, min(10, len(centers))).round().astype(int)
    )
    views = {
        int(Path(view.name).stem) if frame_id is None else frame_id(view.name): view
        for view in model.images.values()
        if view.has_pose
    }
    dense_tree = cKDTree(dense) if dense is not None and len(dense) else None

    def collect(scale, rotation, shift):
        point_list, xy_list, center_list, bearing_list = [], [], [], []
        for index in selected:
            view = views[trajectory["frames"][index]]
            camera = model.cameras[view.camera_id]
            K = camera.calibration_matrix()
            size = camera.width, camera.height
            center, camera_rotation = centers[index], rotations[index]
            observations = [p for p in view.points2D if p.has_point3D()]
            if len(observations) < 30:
                continue
            uv = np.asarray([p.xy for p in observations])
            points = np.asarray(
                [model.points3D[p.point3D_id].xyz for p in observations]
            )
            if dense_tree is not None:
                points = dense[dense_tree.query(points)[1]]
            crop_height = height * scale / initial_scale + scale * rotation[2] @ (
                center - centers[0]
            )
            crop_height = np.clip(
                crop_height, max(10.0, 0.5 * height), max(10.0, 3.0 * height)
            )
            crop, transform = crop_from_estimate(
                images,
                K,
                rotation @ camera_rotation,
                scale * rotation[:2] @ center + shift,
                crop_height,
                size,
                margin=1.4,
                pad_m=20.0,
            )
            with Image.open(image_dir / view.name) as image:
                u, v, confidence = matcher(
                    np.asarray(image.convert("RGB")), crop, n=8000
                )
            distance, closest = cKDTree(uv).query(u, distance_upper_bound=4.0)
            use = (confidence > 0.5) & (distance < 4.0)
            points = points[closest[use]]
            xy = v[use] @ transform[:, :2].T + transform[:, 2]
            keep = (
                np.linalg.norm(scale * points @ rotation[:2].T + shift - xy, axis=1)
                < 100.0
            )
            bearings = (
                np.c_[uv[closest[use]][keep], np.ones(keep.sum())]
                @ np.linalg.inv(K).T
                @ camera_rotation.T
            )
            bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
            point_list.append(points[keep])
            xy_list.append(xy[keep])
            center_list.append(np.broadcast_to(center, (keep.sum(), 3)))
            bearing_list.append(bearings)
        if not point_list or sum(map(len, point_list)) < 30:
            raise ValueError("Fewer than 30 image-to-map point correspondences")
        return dict(
            points=np.concatenate(point_list),
            xy=np.concatenate(xy_list),
            centers=np.concatenate(center_list),
            bearings=np.concatenate(bearing_list),
        )

    def robust_fit(matches, threshold):
        solver = ransac_fixed_tilt if fixed_tilt else fit_dop
        fit, inliers = solver(matches["points"], matches["xy"], threshold, tilt)
        if fit is None or inliers.sum() < 30:
            raise ValueError(f"Fewer than 30 image-to-map inliers at {threshold:g} m")
        return fit, inliers

    if guide is not None:
        scale, rotation, shift = guide
        return collect(scale, rotation, shift[:2])

    first = collect(initial_scale, tilt, origin - initial_scale * tilt[:2] @ centers[0])
    fit, _ = robust_fit(first, 5.0)
    try:
        second = collect(*fit)
    except ValueError:
        second = first
    fit, inliers = robust_fit(second, 1.5)
    return fit, {**second, "inliers": inliers}
