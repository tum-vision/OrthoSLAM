"""Prepare calibrated frames and inertial readings for VINS-Mono."""

import hashlib
import json

import cv2
import numpy as np


def prepare(scene, dataset, frames, output):
    output = output.resolve()
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    estimates = output / "output"
    estimates.mkdir(exist_ok=True)
    stream = scene.stream
    scale = 1.0 if dataset == "MovingDrone" else 0.5
    wh = tuple(round(value * scale) for value in scene.size)
    K = scene.K.copy()
    K[:2, :2] *= scale
    K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
    source = scene.images(include_map=False)
    paths = []
    try:
        for frame in frames:
            gray = cv2.cvtColor(source.frame(frame), cv2.COLOR_RGB2GRAY)
            path = image_dir / f"{frame:06d}.png"
            if not cv2.imwrite(
                str(path), cv2.resize(gray, wh, interpolation=cv2.INTER_AREA)
            ):
                raise OSError(f"Could not write {path}")
            paths.append(str(path))
    finally:
        source.close()
    basis = np.eye(3)
    if dataset == "MovingDrone":
        basis = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    elif dataset == "UAVScenes":
        basis = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
    Q = basis @ stream.Q.T
    lever = -Q @ stream.lever
    camera_times = np.array([stream.time(frame) for frame in frames])
    low, high = np.searchsorted(
        stream.imu_times, [camera_times[0] - 1, camera_times[-1] + 0.1]
    )
    stamps = stream.imu_times[low:high]
    samples = stream.imu[low:high]
    if len(samples) < 2 or stamps[0] > camera_times[0] or stamps[-1] < camera_times[-1]:
        raise ValueError("IMU readings must span the selected camera frames")
    shift = 10.0 - camera_times[0]
    imu = np.c_[stamps + shift, samples[:, :3] @ basis.T, samples[:, 3:] @ basis.T]
    np.savez_compressed(
        output / "inputs.npz", image_times=camera_times + shift, imu=imu
    )
    gyro, accel, gyro_walk, accel_walk = stream.noise
    noise_scale = np.sqrt(np.median(np.diff(stamps)))
    options = dict(
        imu_topic="/imu0",
        image_topic="/cam0/image_raw",
        output_path=str(estimates),
        model_type="PINHOLE",
        camera_name="calibrated",
        image_width=wh[0],
        image_height=wh[1],
        estimate_extrinsic=0,
        max_cnt=150,
        min_dist=30,
        freq=0,
        F_threshold=1.0,
        show_track=0,
        equalize=1,
        fisheye=0,
        max_solver_time=0.04,
        max_num_iterations=8,
        keyframe_parallax=10.0,
        g_norm=float(np.linalg.norm(stream.gravity)),
        loop_closure=0,
        load_previous_pose_graph=0,
        fast_relocalization=0,
        pose_graph_save_path=str(estimates),
        estimate_td=0,
        td=0.0,
        rolling_shutter=0,
        rolling_shutter_tr=0.0,
        save_image=0,
        visualize_imu_forward=0,
        visualize_camera_size=0.4,
        gyr_n=float(gyro / noise_scale),
        acc_n=float(accel / noise_scale),
        gyr_w=float(gyro_walk),
        acc_w=float(accel_walk),
    )
    config = cv2.FileStorage(str(output / "config.yaml"), cv2.FILE_STORAGE_WRITE)
    try:
        for key, value in options.items():
            config.write(key, value)
        for name, values in (
            ("distortion_parameters", dict(k1=0.0, k2=0.0, p1=0.0, p2=0.0)),
            (
                "projection_parameters",
                dict(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]),
            ),
        ):
            config.startWriteStruct(name, cv2.FileNode_MAP)
            for key, value in values.items():
                config.write(key, float(value))
            config.endWriteStruct()
        config.write("extrinsicRotation", Q)
        config.write("extrinsicTranslation", lever[:, None])
    finally:
        config.release()
    manifest = dict(
        frames=len(frames),
        first_frame=frames[0],
        image_width=wh[0],
        image_height=wh[1],
        images=paths,
        K=K.tolist(),
        R_camera_to_imu=Q.tolist(),
        p_camera_in_imu=lever.tolist(),
    )
    for kind, name in (("input", "inputs.npz"), ("config", "config.yaml")):
        manifest[kind + "_file"] = name
        manifest[kind + "_sha256"] = hashlib.sha256(
            (output / name).read_bytes()
        ).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
