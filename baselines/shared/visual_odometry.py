"""Run the published DROID-SLAM and DPVO models on calibrated scene frames."""

from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def run_local(method, scene, frames, checkout, checkpoint, buffer):
    import torch

    torch.manual_seed(0)
    np.random.seed(0)
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    source = scene.images(include_map=False)
    checkout = Path(checkout).resolve()
    checkpoint = str(Path(checkpoint).resolve())
    area = 384 * 512 if method == "droid" else 320 * 512
    scale = min(1.0, np.sqrt(area / np.prod(scene.size)))
    w, h = (int(v * scale) // 8 * 8 for v in scene.size)
    sx, sy = np.array([w, h]) / scene.size
    K = scene.K
    calibration = torch.tensor(
        [
            K[0, 0] * sx,
            K[1, 1] * sy,
            (K[0, 2] + 0.5) * sx - 0.5,
            (K[1, 2] + 0.5) * sy - 0.5,
        ],
        dtype=torch.float32,
    )

    def read(frame):
        image = cv2.resize(source.frame(frame), (w, h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(image[..., ::-1])).permute(2, 0, 1)

    try:
        if method == "droid":
            from baselines.droid_slam.odometry import run
        else:
            from baselines.dpvo.odometry import run
        poses, frames = run(
            checkout, checkpoint, frames, read, calibration, w, h, buffer
        )
    finally:
        source.close()
    frames = np.asarray(frames, dtype=int)
    if len(poses) != len(frames) or len(set(frames)) != len(frames):
        raise RuntimeError("Native odometry returned an invalid frame grid")
    valid = np.isfinite(poses).all(axis=1) & (
        np.linalg.norm(poses[:, 3:], axis=1) > 0.5
    )
    return dict(
        frames=frames[valid],
        C=poses[valid, :3],
        R=Rotation.from_quat(poses[valid, 3:]).as_matrix(),
    )
