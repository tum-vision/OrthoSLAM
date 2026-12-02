"""Stream calibrated monocular images and inertial readings to ORB-SLAM3."""

import subprocess

import cv2
import numpy as np


def config_text(K, wh, stream, fps, features):
    # Stream Q and lever describe IMU -> camera. ORB expects camera -> IMU.
    R = stream.Q.T
    p = -R @ stream.lever
    T = np.eye(4, dtype=np.float32)
    T[:3, :3], T[:3, 3] = R, p
    mat = ", ".join(f"{x:.9e}" for x in T.ravel())
    ng, na, gw, aw = stream.noise
    freq = 1 / np.median(np.diff(stream.imu_times))
    return f"""%YAML:1.0
File.version: "1.0"
Camera.type: "PinHole"
Camera1.fx: {float(K[0, 0]):.9e}
Camera1.fy: {float(K[1, 1]):.9e}
Camera1.cx: {float(K[0, 2]):.9e}
Camera1.cy: {float(K[1, 2]):.9e}
Camera1.k1: 0.0
Camera1.k2: 0.0
Camera1.p1: 0.0
Camera1.p2: 0.0
Camera.width: {int(wh[0])}
Camera.height: {int(wh[1])}
Camera.newWidth: {int(wh[0])}
Camera.newHeight: {int(wh[1])}
Camera.fps: {int(fps)}
Camera.RGB: 1
IMU.T_b_c1: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{mat}]
IMU.NoiseGyro: {float(ng):.9e}
IMU.NoiseAcc: {float(na):.9e}
IMU.GyroWalk: {float(gw):.9e}
IMU.AccWalk: {float(aw):.9e}
IMU.Frequency: {float(freq):.9e}
ORBextractor.nFeatures: {features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -3.5
Viewer.ViewpointF: 500.0
"""


def run(scene, frames, binary, vocabulary, output, scale, frame_rate, features=1000):
    stream = scene.stream
    source = scene.images(include_map=False, map_type=cv2.CV_32FC1)
    K = scene.K.copy()
    K[:2, :2] *= scale
    K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
    width, height = (round(d * scale) for d in scene.size)
    shape = (width, height)
    output.mkdir(parents=True, exist_ok=True)
    config, csv, log = (
        output / name for name in ("camera.yaml", "poses.csv", "orbslam3.log")
    )
    config.write_text(config_text(K, shape, stream, frame_rate, features))
    try:
        with log.open("wb") as file:
            process = subprocess.Popen(
                [str(binary.resolve()), str(vocabulary), str(config), str(csv)],
                stdin=subprocess.PIPE,
                stdout=file,
                stderr=subprocess.STDOUT,
            )
            try:
                k = (
                    int(
                        np.searchsorted(
                            stream.imu_times, stream.time(frames[0]), side="right"
                        )
                    )
                    - 1
                )
                for frame in frames:
                    timestamp = stream.time(frame)
                    stop = int(
                        np.searchsorted(stream.imu_times, timestamp, side="right")
                    )
                    gray = cv2.cvtColor(source.frame(frame), cv2.COLOR_RGB2GRAY)
                    if scale != 1:
                        gray = cv2.resize(gray, shape, interpolation=cv2.INTER_AREA)
                    if gray.shape != (height, width):
                        raise ValueError(
                            f"Frame {frame} dimensions differ from the tracker camera"
                        )
                    gray = np.ascontiguousarray(gray, dtype=np.uint8)
                    process.stdin.write(
                        f"FRAME {frame} {timestamp:.12f} {width} {height} {stop - k}\n".encode()
                    )
                    for i in range(k, stop):
                        gx, gy, gz, ax, ay, az = stream.imu[i]
                        process.stdin.write(
                            f"{stream.imu_times[i]:.12f} {ax:.9g} {ay:.9g} {az:.9g} {gx:.9g} {gy:.9g} {gz:.9g}\n".encode()
                        )
                    process.stdin.write(gray.tobytes())
                    k = stop
                process.stdin.close()
            except BrokenPipeError as exc:
                process.wait()
                raise RuntimeError(
                    f"ORB-SLAM3 stopped while reading inputs. See {log}"
                ) from exc
            except BaseException:
                process.terminate()
                process.wait()
                raise
            if process.wait():
                raise RuntimeError(f"ORB-SLAM3 failed. See {log}")
    finally:
        source.close()
    rows = np.genfromtxt(csv, delimiter=",", names=True, ndmin=1)
    if not np.array_equal(rows["frame"], frames):
        raise ValueError("ORB-SLAM3 output frame IDs differ from the requested frames")
    valid = np.isfinite(rows["cx"]) & rows["gauge_valid"].astype(bool)
    centers = np.column_stack([rows[k] for k in ("cx", "cy", "cz")])
    rotations = np.column_stack(
        [rows[f"r{i}{j}"] for i in range(3) for j in range(3)]
    ).reshape(-1, 3, 3)
    np.savez_compressed(
        output / "local.npz",
        frames=rows["frame"][valid].astype(int),
        C=centers[valid],
        R=rotations[valid],
    )
