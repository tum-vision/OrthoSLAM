"""Pack synchronized camera timestamps, IMU readings, and optional altitude."""

import argparse
import json
from pathlib import Path

import numpy as np

from orthoslam.sensor_stream import SensorStream


def prepare(camera, imu, calibration, output):
    rows = np.genfromtxt(camera, delimiter=",", names=True, ndmin=1)
    inertial = np.genfromtxt(imu, delimiter=",", names=True, ndmin=1)
    frames = rows["frame"].astype(int)
    if not np.array_equal(frames, rows["frame"]):
        raise ValueError("Frame IDs must be integers")
    metadata = json.loads(calibration.read_text())
    metadata.update(schema="orthostereo_sensors_v1", admitted_to_estimator=True)
    if "prefix_gyro_mean" not in metadata:
        prefix = inertial["time"] < rows["time"][0]
        gyro = np.column_stack([inertial[key] for key in ("gx", "gy", "gz")])
        metadata["prefix_gyro_mean"] = (
            gyro[prefix].mean(axis=0).tolist() if prefix.any() else [0.0, 0.0, 0.0]
        )
    data = dict(
        frames=frames,
        camera_times=rows["time"],
        imu_times=inertial["time"],
        imu=np.column_stack(
            [inertial[key] for key in ("gx", "gy", "gz", "ax", "ay", "az")]
        ),
        altitude=rows["altitude"]
        if "altitude" in rows.dtype.names
        else np.zeros(len(rows)),
    )
    SensorStream(**data, metadata=metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data, metadata=json.dumps(metadata))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path, help="CSV with frame,time[,altitude]")
    parser.add_argument("imu", type=Path, help="CSV with time,gx,gy,gz,ax,ay,az")
    parser.add_argument("calibration", type=Path, help="IMU calibration JSON")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.camera, args.imu, args.calibration, args.output)


if __name__ == "__main__":
    main()
