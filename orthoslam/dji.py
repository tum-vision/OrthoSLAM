"""Read DJI Onboard SDK topics and video subtitle altitude."""

import json
import re

import numpy as np

from .sensor_stream import SensorStream


IMU_TOPIC = "/dji_osdk_ros/imu"
ALTITUDE_TOPIC = "/dji_osdk_ros/gps_position"
TIMECODE = r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
RELATIVE_ALTITUDE = re.compile(
    r"\b(?:rel_alt|relative_altitude)\s*[:=]\s*([+-]?\d+(?:\.\d+)?)", re.I
)


def read_csv_imu(path):
    rows = np.genfromtxt(path, delimiter=",", names=True, ndmin=1)
    return rows["time"], np.column_stack(
        [rows[k] for k in ("gx", "gy", "gz", "ax", "ay", "az")]
    )


def read_bag(path, imu_topic=IMU_TOPIC, altitude_topic=ALTITUDE_TOPIC):
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise RuntimeError(
            "Install the DJI bag reader with pip install -e '.[dji]'"
        ) from exc

    imu, altitude = [], []
    with AnyReader([path]) as reader:
        connections = [
            c for c in reader.connections if c.topic in (imu_topic, altitude_topic)
        ]
        if not any(c.topic == imu_topic for c in connections):
            raise ValueError(f"DJI bag has no IMU topic {imu_topic}")
        for connection, timestamp, raw in reader.messages(connections=connections):
            message = reader.deserialize(raw, connection.msgtype)
            if hasattr(message, "header"):
                stamp = message.header.stamp
                header_time = stamp.sec * 1_000_000_000 + stamp.nanosec
                if header_time > 0:
                    timestamp = header_time
            time = timestamp * 1e-9
            if connection.topic == imu_topic:
                angular = message.angular_velocity
                acceleration = message.linear_acceleration
                imu.append(
                    (
                        time,
                        angular.x,
                        angular.y,
                        angular.z,
                        acceleration.x,
                        acceleration.y,
                        acceleration.z,
                    )
                )
            else:
                height = (
                    message.altitude if hasattr(message, "altitude") else message.data
                )
                if np.isfinite(height):
                    altitude.append((time, height))
    data = np.asarray(imu, dtype=float).reshape(-1, 7)
    if len(data) < 3:
        raise ValueError("DJI bag contains fewer than three IMU measurements")
    _, index = np.unique(data[:, 0], return_index=True)
    return data[index, 0], data[index, 1:], np.asarray(altitude).reshape(-1, 2)


def subtitle_altitude(path, video_times, offset=0.0):
    def seconds(groups):
        h, m, s, ms = map(int, groups)
        return h * 3600 + m * 60 + s + ms / 1000

    samples = []
    end_time = None
    for caption in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig")):
        span = re.search(TIMECODE + r"\s*-->\s*" + TIMECODE, caption)
        height = RELATIVE_ALTITUDE.search(caption)
        if height and span:
            samples.append((seconds(span.groups()[:4]), float(height[1])))
            end_time = seconds(span.groups()[4:])
    if len(samples) < 2:
        raise ValueError("DJI subtitles must contain at least two rel_alt measurements")
    time, heights = np.asarray(samples).T
    queries = video_times - video_times[0] + offset
    if (
        np.any(np.diff(time) <= 0)
        or queries[0] < time[0] - 0.001
        or queries[-1] > end_time + 0.001
    ):
        raise ValueError("DJI subtitle times do not cover the video interval")
    return np.interp(queries, time, heights)


def sensor_stream(
    video_times,
    calibration,
    *,
    bag=None,
    imu_csv=None,
    subtitles=None,
    subtitle_offset=0.0,
    imu_topic=IMU_TOPIC,
    altitude_topic=ALTITUDE_TOPIC,
):
    metadata = json.loads(calibration.read_text())
    if bag is not None:
        imu_times, imu, height_data = read_bag(bag, imu_topic, altitude_topic)
    else:
        imu_times, imu = read_csv_imu(imu_csv)
        height_data = np.empty((0, 2))
    height = np.zeros(len(video_times))
    source = None
    if subtitles is not None:
        height = subtitle_altitude(subtitles, video_times, subtitle_offset)
        source = "DJI subtitle relative altitude"
    elif len(height_data) >= 2:
        times, i = np.unique(height_data[:, 0], return_index=True)
        # A low-rate altitude topic may start or finish within one sample of the camera interval.
        period = np.median(np.diff(times)) if len(times) > 1 else 0.0
        if (
            len(times) >= 2
            and video_times[0] >= times[0] - period
            and video_times[-1] <= times[-1] + period
        ):
            height = np.interp(video_times, times, height_data[i, 1])
            source = altitude_topic
    metadata.update(
        schema="orthostereo_sensors_v1",
        admitted_to_estimator=True,
        altitude_source=source,
    )
    # ROS stamps are quantized to nanoseconds. Align boundary values within rounding precision.
    video_times = np.asarray(video_times).copy()
    tolerance = max(1e-9, 2 * np.spacing(np.abs(video_times).max()))
    if 0 < imu_times[0] - video_times[0] <= tolerance:
        video_times[0] = imu_times[0]
    if 0 < video_times[-1] - imu_times[-1] <= tolerance:
        video_times[-1] = imu_times[-1]
    stream = SensorStream(
        np.arange(len(video_times)), video_times, imu_times, imu, height, metadata
    )
    return stream, source
