"""Recorded sensor input and window construction. Contains no GT interface."""

import json

import numpy as np


class SensorStream:
    def __init__(
        self, frames, camera_times, imu_times, imu, altitude, metadata, attitude=None
    ):
        self.frames = np.asarray(frames, int)
        self.camera_times = np.asarray(camera_times, float)
        self.imu_times = np.asarray(imu_times, float)
        self.imu = np.asarray(imu, float)
        self.altitude = np.asarray(altitude, float)
        self.metadata = dict(metadata)
        # Optional recorded flight-controller attitude: one camera-to-world unit quaternion (x, y, z, w)
        # per frame, already composed with the body-to-camera mounting during preparation.
        self.attitude_q = None if attitude is None else np.asarray(attitude, float)
        if self.attitude_q is not None and (
            self.attitude_q.shape != (len(self.frames), 4)
            or not np.isfinite(self.attitude_q).all()
            or np.any(np.abs(np.linalg.norm(self.attitude_q, axis=1) - 1) > 1e-6)
            or not metadata.get("attitude_source")
        ):
            raise ValueError("Invalid recorded attitude channel")
        if (
            self.frames.ndim != 1
            or len(self.frames) < 2
            or np.any(np.diff(self.frames) != 1)
            or self.camera_times.shape != self.frames.shape
            or self.altitude.shape != self.frames.shape
            or self.imu_times.ndim != 1
            or len(self.imu_times) < 3
            or self.imu.shape != (len(self.imu_times), 6)
            or any(
                not np.isfinite(v).all()
                for v in (self.camera_times, self.imu_times, self.imu, self.altitude)
            )
            or np.any(np.diff(self.camera_times) <= 0)
            or np.any(np.diff(self.imu_times) <= 0)
            or self.imu_times[0] > self.camera_times[0]
            or self.imu_times[-1] < self.camera_times[-1]
        ):
            raise ValueError("Invalid or incomplete sensor stream")
        if metadata.get("schema") != "orthostereo_sensors_v1" or not metadata.get(
            "admitted_to_estimator"
        ):
            raise ValueError("Sensor file has not passed its preparation checks")
        self.noise = np.asarray(metadata["imu_noise"], float)
        self.Q = np.asarray(metadata["R_imu_to_camera"], float)
        self.lever = np.asarray(metadata["p_imu_in_camera"], float)
        self.gravity = np.asarray(metadata["gravity_world"], float)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            expected = {
                "frames",
                "camera_times",
                "imu_times",
                "imu",
                "altitude",
                "metadata",
            }
            if set(z.files) - {"attitude"} != expected:
                raise ValueError("Estimator sensor file contains unexpected fields")
            return cls(
                **{k: z[k] for k in expected - {"metadata"}},
                metadata=json.loads(str(z["metadata"])),
                attitude=z["attitude"] if "attitude" in z.files else None,
            )

    def shift_camera_times(self, offset_s):
        """Apply a camera-to-IMU time offset (image stamp + offset = IMU time) measured offline.

        The prepared streams carry the published FAST-LIVO2 offsets where one
        exists and zero elsewhere. This method applies the remaining correction
        and checks IMU coverage of the resulting camera interval.
        """
        offset_s = float(offset_s)
        if not np.isfinite(offset_s) or abs(offset_s) > 1.0:
            raise ValueError("Implausible camera time offset")
        shifted = self.camera_times + offset_s
        if self.imu_times[0] > shifted[0] or self.imu_times[-1] < shifted[-1]:
            raise ValueError("Shifted camera interval leaves the IMU recording")
        self.camera_times = shifted
        return self

    def index(self, frame):
        i = int(frame) - int(self.frames[0])
        if not 0 <= i < len(self.frames):
            raise ValueError("Frame outside sensor stream")
        return i

    def time(self, frame):
        return float(self.camera_times[self.index(frame)])

    def gravity_attitude(self, frame, duration=1.0):
        """Return a camera-to-world tilt whose vertical comes from past accelerometer samples.

        The yaw is deliberately arbitrary: the orthographic known-vertical
        solver estimates it from image correspondences.  Only samples at or
        before the image timestamp are used, so initialization remains causal.
        """
        duration = float(duration)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Gravity averaging duration must be positive")
        t = self.time(frame)
        use = (self.imu_times <= t) & (self.imu_times >= t - duration)
        if not np.any(use):
            # A stream may begin exactly at the first camera timestamp.  The
            # latest available sample is still causal and has declared noise.
            i = np.searchsorted(self.imu_times, t, side="right") - 1
            if i < 0:
                raise ValueError("No causal accelerometer sample for this frame")
            use[i] = True
        acceleration = self.imu[use, 3:].mean(axis=0)
        norm = float(np.linalg.norm(acceleration))
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("Invalid accelerometer vertical estimate")
        up = self.Q @ (acceleration / norm)
        up /= np.linalg.norm(up)

        # Minimal proper rotation mapping the measured camera-frame vertical
        # to world +Z.  Any world-yaw choice is equivalent for the solver.
        target = np.array([0.0, 0.0, 1.0])
        cross = np.cross(up, target)
        sine = float(np.linalg.norm(cross))
        cosine = float(np.clip(up @ target, -1.0, 1.0))
        if sine < 1e-12:
            R = np.eye(3) if cosine > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            K = np.array(
                [
                    [0.0, -cross[2], cross[1]],
                    [cross[2], 0.0, -cross[0]],
                    [-cross[1], cross[0], 0.0],
                ]
            )
            R = np.eye(3) + K + K @ K * ((1.0 - cosine) / (sine * sine))
        return R
