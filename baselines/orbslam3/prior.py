"""Propagate the camera prior to the first available metric ORB-SLAM3 pose."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class CropPrior:
    R: np.ndarray
    xy: np.ndarray
    dz: float
    radius: float
    tilt_sigma: float
    heading_sigma: float


def skew(vector):
    x, y, z = vector
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def preintegrate(stream, t0, t1):
    """Integrate zero-bias IMU increments, covariance, and bias sensitivity."""
    inside = stream.imu_times[(stream.imu_times > t0) & (stream.imu_times < t1)]
    times = np.r_[t0, inside, t1]
    indices = np.searchsorted(stream.imu_times, times[:-1], side="right") - 1
    steps = np.diff(times)
    if indices[0] < 0 or t1 > stream.imu_times[-1] or np.any(steps > 0.05):
        raise ValueError("IMU data do not cover the prior propagation interval")

    rotation = np.eye(3)
    position, velocity = np.zeros(3), np.zeros(3)
    covariance = np.zeros((15, 15))
    jacobian = np.zeros((15, 6))
    jacobian[9:] = np.eye(6)
    gyro, accel, gyro_walk, accel_walk = stream.noise
    for dt, (wx, wy, wz, ax, ay, az) in zip(steps, stream.imu[indices]):
        angular_increment = np.array([wx, wy, wz]) * dt
        acceleration = np.array([ax, ay, az])
        delta_R = Rotation.from_rotvec(angular_increment).as_matrix()
        theta = np.linalg.norm(angular_increment)
        W = skew(angular_increment)
        b = 0.5 - theta * theta / 24 if theta < 1e-5 else (1 - np.cos(theta)) / theta**2
        c = (
            1 / 6 - theta * theta / 120
            if theta < 1e-5
            else (theta - np.sin(theta)) / theta**3
        )
        right_jacobian = np.eye(3) - b * W + c * W @ W

        F = np.eye(15)
        F[:3, :3] = delta_R.T
        F[:3, 9:12] = -right_jacobian * dt
        F[3:6, :3] = -0.5 * rotation @ skew(acceleration) * dt**2
        F[3:6, 6:9] = np.eye(3) * dt
        F[3:6, 12:] = -0.5 * rotation * dt**2
        F[6:9, :3] = -rotation @ skew(acceleration) * dt
        F[6:9, 12:] = -rotation * dt

        G = np.zeros((15, 12))
        G[:3, :3] = -right_jacobian * np.sqrt(dt) * gyro
        G[3:6, 3:6] = -0.5 * rotation * dt**1.5 * accel
        G[6:9, 3:6] = -rotation * np.sqrt(dt) * accel
        G[9:12, 6:9] = np.eye(3) * np.sqrt(dt) * gyro_walk
        G[12:, 9:] = np.eye(3) * np.sqrt(dt) * accel_walk

        covariance = F @ covariance @ F.T + G @ G.T
        jacobian = F @ jacobian
        position += velocity * dt + 0.5 * (rotation @ acceleration) * dt**2
        velocity += rotation @ acceleration * dt
        rotation = rotation @ delta_R

    return rotation, position, velocity, (covariance + covariance.T) * 0.5, jacobian[:9]


def native_velocity(trajectory, stream):
    """Fit end velocity over the contiguous half second after the first pose."""
    frames = trajectory["frames"]
    times = np.array([stream.time(frame) for frame in frames])
    i = np.flatnonzero(
        (frames != frames[0] + np.arange(len(frames))) | (times - times[0] > 0.5)
    )
    length = int(i[0]) if len(i) else len(frames)
    if length < 2:
        return np.zeros(3), 20.0
    t = times[:length] - times[0]
    centers = trajectory["C"][:length] + np.einsum(
        "nij,j->ni", trajectory["R"][:length], stream.lever
    )
    design = (
        np.c_[np.ones(length), t, t * t] if length >= 3 else np.c_[np.ones(length), t]
    )
    coefficients = np.linalg.lstsq(design, centers - centers[0], rcond=None)[0]
    residual = centers - centers[0] - design @ coefficients
    uncertainty = np.linalg.norm(np.std(residual, axis=0)) / max(t[-1], 1e-6)
    return coefficients[1], max(2.0, float(uncertainty))


def propagate(stream, trajectory, start, prior_R, prior_xy, tilt):
    """Transfer the noisy heading, position, and tilt to the first metric pose."""
    first = int(trajectory["frames"][0])
    relative = prior_R @ tilt.T
    yaw = np.arctan2(relative[1, 0] - relative[0, 1], relative[0, 0] + relative[1, 1])
    initial = Rotation.from_euler("z", yaw).as_matrix() @ tilt
    tilt_sigma, heading_sigma = np.radians([0.3, 10.0])
    if first == start:
        return CropPrior(initial, prior_xy, 0.0, 30.0, tilt_sigma, heading_sigma)

    t0, t1 = stream.time(start), stream.time(first)
    delay = t1 - t0
    delta_R, position, velocity, covariance, jacobian = preintegrate(stream, t0, t1)
    imu_initial = initial @ stream.Q
    rotation = imu_initial @ delta_R @ stream.Q.T
    to_map = rotation @ trajectory["R"][0].T
    native_v, velocity_sigma = native_velocity(trajectory, stream)
    # Recover displacement from end velocity and integrated specific force.
    imu_displacement = (
        (to_map @ native_v) * delay
        - imu_initial @ (delay * velocity - position)
        - 0.5 * stream.gravity * delay**2
    )
    displacement = imu_displacement - rotation @ stream.lever + initial @ stream.lever

    A = np.c_[np.zeros((3, 3)), np.eye(3), -delay * np.eye(3)]
    position_covariance = A @ covariance[:9, :9] @ A.T
    bias_sigma = np.asarray(stream.metadata["initial_bias_sigma"])
    J = A @ jacobian * np.repeat(bias_sigma, 3)
    position_covariance += J @ J.T
    pose_sigma = (
        np.linalg.norm(displacement) * heading_sigma
        + 0.5 * 9.81 * tilt_sigma * delay**2
    )
    uncertainty = float(
        np.sqrt(max(0.0, np.linalg.eigvalsh(position_covariance).max()))
        + velocity_sigma * delay
        + pose_sigma
    )
    gyro_sigma = (
        np.sqrt(max(0.0, np.linalg.eigvalsh(covariance[:3, :3]).max()))
        + bias_sigma[0] * delay
    )
    return CropPrior(
        rotation,
        prior_xy + displacement[:2],
        float(displacement[2]),
        30.0 + 3 * uncertainty,
        np.hypot(tilt_sigma, gyro_sigma),
        np.hypot(heading_sigma, gyro_sigma),
    )
