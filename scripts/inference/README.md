# Inference on a drone recording

Run [run.py](run.py) with a prepared scene directory or pass `--video`,
`--intrinsics`, and `--dop` directly. No reference trajectory is needed.

## Video, maps, and calibration

- Supply the video at the resolution used for camera calibration. The camera
  JSON contains `fx`, `fy`, `cx`, and `cy` in pixels and can specify `width`
  and `height`. The model uses a pinhole camera. For distorted footage, pass
  `--rectification` with `raw_K`, `raw_distortion`, `rectified_K`, `width`,
  and `height`.
- The digital orthophoto (DOP) is an 8-bit RGB, north-up GeoTIFF with square
  pixels in a projected coordinate system in meters. The optional digital
  surface model (DSM) uses the same coordinate system. Supply it with
  `--dsm` and give the first camera elevation in its height reference, either
  in the known first pose or with `--camera-elevation`.
- The IMU-to-camera calibration JSON supplies the 3 × 3 `R_imu_to_camera`
  rotation, the `p_imu_in_camera` lever arm in meters, and `imu_noise` in
  the order gyro density, accelerometer density, gyro bias walk, and
  accelerometer bias walk. Set `gravity_world` to `[0, 0, -9.81]` for a
  map with Z up. The camera and IMU must have a fixed relative orientation
  during the flight.

## DJI and prepared sensor inputs

| Input | Flags |
| --- | --- |
| DJI Onboard SDK ROS bag | Install `pip install -e '.[dji]'` and pass `--dji-bag flight.bag --imu-calibration imu.json`. The default topics are `/dji_osdk_ros/imu` and `/dji_osdk_ros/gps_position`. To use a recorded takeoff-relative altitude, pass `--altitude-topic /dji_osdk_ros/height_above_takeoff`. |
| DJI video with an SRT subtitle file | Pass `--dji-srt flight.SRT` to read the `rel_alt` field. Also supply synchronized gyroscope and accelerometer readings with `--imu-csv imu.csv` or `--dji-bag flight.bag`, and the IMU calibration. The CSV columns are `time,gx,gy,gz,ax,ay,az`, in seconds, radians per second, and meters per second squared. |
| Prepared sensor stream | Pass `--sensors sensors.npz`, or keep the sensor file in the prepared scene directory. Use [prepare_sensors.py](../../datasets/prepare_sensors.py) for a timestamped CSV export with an optional altitude column. |

For a bag or IMU CSV, give `--camera-times frame_times.csv` with columns
`frame,time`, starting at frame zero in the sensor clock. For constant-rate
video, `--video-start-time` sets the first frame time in that clock and
subsequent timestamps come from the video rate. The bag reader uses the
message header timestamp when present and the recording timestamp otherwise.
Altitude is optional and is differenced from the first frame. With a
prepared sensor file without altitude, use `--altitude-sigma 0`.

## Starting the estimator

- **Known first pose.** Pass `--first-pose first_pose.json` with a 3 × 3
  camera-to-world rotation `R`, a camera center `C` with three coordinates
  in the map frame, and `agl` in meters. OrthoSLAM keeps that starting pose
  and checks the map matches against it. The first image must overlap the DOP.
- **Coarse prior.** Pass `--prior prior.json` with `R`, `xy`, and `agl`,
  or `--xy EAST NORTH --heading DEGREES --agl METERS`. Heading is the
  counterclockwise angle of the image-right axis from map east. OrthoSLAM
  matches a crop and fits the first pose. By default the initial tilt comes
  from the accelerometer. Start while the camera is moving steadily, or use
  `--prior-tilt` with an independently measured rotation when the drone is
  accelerating.
- **Map retrieval.** Pass `--agl-range MIN MAX` in meters. The estimator
  retrieves a crop and estimates the first pose from its orthophoto
  matches. The default cache is `OUTPUT/dop_index`. Use `--index` to reuse an
  index across runs that share the map and camera. For synchronous,
  DOP-only runs, `--retrieval-strategy delayed` starts with local
  visual-inertial tracking and anchors when it verifies a map location.

The estimator writes causal and refined poses to `trajectory.npz`, a 2D
orthophoto overlay to `trajectory.png`, and a colored point cloud and camera
frusta to `map.ply`. Use `map_origin.json` to convert the PLY's local
coordinates back to the trajectory frame. Without a supplied elevation, the
height origin is the first camera.
