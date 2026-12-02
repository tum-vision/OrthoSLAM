#!/usr/bin/env python3
"""Summarize orientation error, landmark relief, and the loss of map tracks."""

import argparse
import json

import numpy as np
from scipy.spatial.transform import Rotation

from orthoslam.input import load_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory")
    parser.add_argument(
        "--reference", help="Optional camera-to-world reference rotations"
    )
    args = parser.parse_args()
    data = load_arrays(args.trajectory)
    frames, tracks = data["statistics_frames"], data["map_tracks"]
    relief = data["matched_relief_m"]
    zeros = frames[tracks == 0]
    segments = np.split(zeros, np.flatnonzero(np.diff(zeros) != 1) + 1)
    result = dict(
        matched_relief_m=float(np.median(relief)) if len(relief) else None,
        keyframes=int(data["is_keyframe"].sum()) + 1,
        intervals_without_map_tracks=[
            [int(seg[0]), int(seg[-1])] for seg in segments if len(seg)
        ],
    )
    if args.reference:
        ref = load_arrays(args.reference)["R"][data["frames"]]
        poses = data["causal_R"]
        valid = np.isfinite(poses).all(axis=(1, 2)) & np.isfinite(ref).all(axis=(1, 2))
        result.update(median_tilt_deg=None, median_yaw_deg=None)
        if valid.any():
            errors = poses[valid] @ ref[valid].transpose(0, 2, 1)
            vector = np.degrees(Rotation.from_matrix(errors).as_rotvec())
            result["median_tilt_deg"] = float(
                np.median(np.linalg.norm(vector[:, :2], axis=1))
            )
            result["median_yaw_deg"] = float(np.median(np.abs(vector[:, 2])))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
