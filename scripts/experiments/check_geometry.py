#!/usr/bin/env python3
"""Check the first-order flat-scene tilt predictions in Supplement Section A."""

import json

import numpy as np

from orthoslam.geometry import project


PATHS = {
    "hover": np.zeros((4, 2)),
    "straight": np.array([[-15.0, 0.0], [-5.0, 0.0], [5.0, 0.0], [15.0, 0.0]]),
    "turn": np.array([[-15.0, -10.0], [15.0, -10.0], [-15.0, 10.0], [15.0, 10.0]]),
}
K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 480.0], [0.0, 0.0, 1.0]])
R = np.diag([1.0, -1.0, -1.0])
VERTICAL = np.array([0.0, 0.0, 1.0])


def tilt_modes(centers, points):
    camera_modes, point_modes, gravity_modes = [], [], []
    for axis in np.eye(3)[:2]:
        datum = np.cross(axis, centers[0])[2] * VERTICAL
        camera_modes.append(np.cross(axis, centers) - datum)
        point_modes.append(np.cross(axis, points) - datum)
        gravity_modes.append(R.T @ np.cross(VERTICAL, axis))
    return (
        np.asarray(camera_modes),
        np.asarray(point_modes),
        np.column_stack(gravity_modes),
    )


def projection_derivative(axis, center, points, camera_change, point_change):
    rays = points - center
    image = rays @ R @ K.T
    ray_change = point_change - camera_change - np.cross(axis, rays)
    change = ray_change @ R @ K.T
    return (change[:, :2] - image[:, :2] * change[:, 2:3] / image[:, 2:3]) / image[
        :, 2:3
    ]


def relative_altitude(centers):
    return (centers[1:, 2] - centers[0, 2]) / 0.5


def rank(matrix):
    return int(np.linalg.matrix_rank(matrix, tol=1e-8))


def check_parameterization(centers, points, correction):
    observations = np.vstack([project(K, R, C, points)[0] for C in centers])
    cartesian = points + correction
    conventional = np.r_[
        (
            np.vstack([project(K, R, C, cartesian)[0] for C in centers]) - observations
        ).ravel(),
        ((cartesian[:, :2] - points[:, :2]) / 0.5).ravel(),
    ]
    mapped_xy = points[:, :2] + correction[:, :2]
    heights = correction[:, 2]
    images = []
    for center in centers:
        camera_points = (mapped_xy - center[:2]) @ R[:2] + (heights - center[2])[
            :, None
        ] * R[2]
        homogeneous = camera_points @ K.T
        images.append(homogeneous[:, :2] / homogeneous[:, 2:3])
    shared = np.r_[
        (np.vstack(images) - observations).ravel(), (correction[:, :2] / 0.5).ravel()
    ]
    return float(np.max(np.abs(conventional - shared)))


def main():
    cases = 0
    max_image_derivative = max_altitude_error = max_parameterization_error = 0.0
    altitude_ranks = {}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        points = np.column_stack([rng.uniform(-25.0, 25.0, (30, 2)), np.zeros(30)])
        correction = np.random.default_rng(seed + 100).normal(0, 0.2, points.shape)
        for path, horizontal in PATHS.items():
            centers = np.column_stack([horizontal, np.full(4, 100.0)])
            camera_modes, point_modes, gravity = tilt_modes(centers, points)
            gravity_rank = rank(gravity)
            assert gravity_rank == 2
            for soft_xy in (False, True):
                for k, axis in enumerate(np.eye(3)[:2]):
                    changes = point_modes[k].copy()
                    map_derivative = changes[:, :2] / 0.5
                    assert np.max(np.abs(map_derivative)) < 1e-8
                    if not soft_xy:
                        changes[:, :2] = 0
                    for center, change in zip(centers, camera_modes[k]):
                        image = projection_derivative(
                            axis, center, points, change, changes
                        )
                        max_image_derivative = max(
                            max_image_derivative, float(np.max(np.abs(image)))
                        )
                delta = horizontal[1:] - horizontal[0]
                expected = np.column_stack([delta[:, 1], -delta[:, 0]]) / 0.5
                step = 1e-5
                measured = np.column_stack(
                    [
                        (
                            relative_altitude(centers + step * mode)
                            - relative_altitude(centers - step * mode)
                        )
                        / (2 * step)
                        for mode in camera_modes
                    ]
                )
                max_altitude_error = max(
                    max_altitude_error, float(np.max(np.abs(measured - expected)))
                )
                altitude_ranks[path] = rank(measured)
                assert (
                    altitude_ranks[path] == {"hover": 0, "straight": 1, "turn": 2}[path]
                )
                if soft_xy:
                    max_parameterization_error = max(
                        max_parameterization_error,
                        check_parameterization(centers, points, correction),
                    )
                cases += 1
    assert (
        max_image_derivative < 1e-8
        and max_altitude_error < 1e-7
        and max_parameterization_error < 1e-10
    )
    print(
        json.dumps(
            dict(
                cases=cases,
                flat_scene_map_and_image_derivative=max_image_derivative,
                altitude_derivative_error=max_altitude_error,
                cartesian_residual_difference=max_parameterization_error,
                altitude_tilt_rank=altitude_ranks,
                gravity_tilt_rank=gravity_rank,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
