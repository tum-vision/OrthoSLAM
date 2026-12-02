# Baselines

Use the original upstream environments for methods with custom CUDA or ROS
dependencies. The adapters use the common `frames`, `C`, and `R` trajectory
format. `C` is the camera center and `R` rotates camera coordinates into
world coordinates. The [pose scorer](../scripts/evaluation/score.py) accepts
these arrays after map registration.

| Method | Code and inputs |
| --- | --- |
| [COLMAP](colmap/) | Calibrated SfM and MVS, followed by alignment of the overhead MVS render on UAVScenes and MovingDrone. MultiFly aligns image-to-DOP matches with fixed initial tilt. |
| COLMAP + Larsson | Fit a map alignment to rays from the calibrated COLMAP images and the corresponding DOP matches. |
| COLMAP + GCP | Sample DSM heights at DOP matches and fit a 3D similarity transform. |
| [Kume et al.](kume/) | Match gravity-rectified images with SIFT or FlexGlue, then run bundle adjustment with map constraints. Both variants share COLMAP and the prepared noisy positions and gravity. |
| [VGGT-SLAM 2.0](vggt_slam/) | Reconstruct sampled frames with estimated intrinsics, then match the overhead render to the DOP. |
| [VidMap](vidmap/) | Run calibrated video reconstruction, then align image-to-DOP matches. MultiFly uses fixed initial tilt. |
| [ORB-SLAM3](orbslam3/) | Run monocular-inertial tracking and align the trajectory at the first tracked pose using a prior-guided DOP crop. |
| [Mao et al.](mao/) | Capture VINS-Mono odometry and keyframe tracks, match against a full-map SIFT index, and fuse map positions in a pose graph. |
| [OrthoTrack](orthotrack/) | Run the upstream tracker with Precise matching and global startup. |
| [DROID-SLAM](droid_slam/) and [DPVO](dpvo/) | Run local odometry, generate DSM-based map anchors with OrthoTrack Turbo, and align the segments between them. |

## Commands

Prepare the [benchmark data](../data/README.md) and install the weights listed
in [checkpoints](../checkpoints/README.md). Run these examples from the
OrthoSLAM checkout. Use MultiFly frame 50 as the evaluation start and the
end frame from [`flights.json`](../configs/flights.json).

### Reconstruction-based baselines

Use PyCOLMAP 4.2.1 with CUDA support and install RoMa v2 as described in the
checkpoint guide. `--sfm` reuses the cameras, images, and dense cloud from a
COLMAP run so that its registration variants share reconstruction inputs.

```sh
scene=data/MovingDrone/scenes/estrel
python -m baselines.colmap.run "$scene" --dataset MovingDrone --output outputs/colmap
python -m baselines.colmap.run --registration larsson "$scene" --dataset MovingDrone \
    --sfm outputs/colmap/sfm --output outputs/colmap-larsson
python -m baselines.colmap.run --registration gcp "$scene" --dataset MovingDrone \
    --sfm outputs/colmap/sfm --output outputs/colmap-gcp
python -m baselines.kume.run "$scene" outputs/colmap/sfm --matcher sift --output outputs/kume-sift
python -m baselines.kume.run "$scene" outputs/colmap/sfm --matcher flexglue --output outputs/kume-flexglue
python -m baselines.vggt_slam.run "$scene" --dataset MovingDrone \
    --checkout /path/to/VGGT-SLAM --python /path/to/vggt-env/bin/python \
    --checkpoint checkpoints/model.pt --output outputs/vggt
python -m baselines.vidmap.run "$scene" --dataset MovingDrone \
    --checkout /path/to/VidMap --python /path/to/vidmap-env/bin/python --output outputs/vidmap
```

### Online baselines

Build the ORB-SLAM3 stream adapter with [build.sh](orbslam3/build.sh) after
building the upstream checkout. The vocabulary comes from the upstream
[ORB-SLAM3 vocabulary archive](https://github.com/UZ-SLAMLab/ORB_SLAM3/blob/master/Vocabulary/ORBvoc.txt.tar.gz).
Choose the desired output interval with `--start` and `--end`. Generate and
reuse the same Turbo anchors for DROID-SLAM and DPVO by running OrthoTrack
with `--fine-matcher turbo`, then passing `--anchors` to both commands.

```sh
scene=data/MovingDrone/scenes/estrel
python -m baselines.dpvo.run "$scene" --checkout /path/to/DPVO \
    --checkpoint /path/to/dpvo.pth --orthotrack /path/to/orthotrack \
    --orthotrack-python /path/to/orthotrack-env/bin/python --start 0 --end 1052 --output outputs/dpvo
python -m baselines.orbslam3.run data/MovingDrone/scenes/berliner_dom4 \
    --binary /path/to/mono_inertial_stream --vocabulary /path/to/ORBvoc.txt \
    --map --start 0 --end 2536 --output outputs/orbslam3
```

For DROID-SLAM, use `python -m baselines.droid_slam.run` with the DROID-SLAM checkout and `droid.pth`. OrthoTrack anchor generation needs the `maps` extra. The scorer
accepts `trajectory.npz` and the scene's `reference.npz`. Use `--offline`
for interpolation in offline experiments and the published sample grid
when comparing sparse trajectory outputs. See the [per-flight scores](../outputs/README.md).
For the MultiFly run of OrthoTrack, use `--stride 2 --min-agl 0`.

ORB-SLAM3 uses the full frame on MovingDrone and half-resolution rectified
frames on UAVScenes and MultiFly. For UAVScenes, the runner applies the
[per-flight camera-to-IMU offsets](../configs/orbslam3_camera_offsets.json)
to the prepared sensor timestamps. On MultiFly, it starts the tracker at
frame zero and begins scoring at frame 50 with `--start 50`.

The `--map` option propagates the starting prior to the first available
metric pose using the IMU and estimated velocity. It searches overlapping
DOP crops with FlexGlue and ranks the pose fits by inlier count. One rigid
transform places the native trajectory in the map frame and preserves its
metric scale. Untracked frames remain missing. Use the full scoring
interval and no interpolation when comparing against the per-flight scores.

### Run and score a complete flight

This example runs OrthoTrack Precise on MovingDrone `estrel`, then scores
all 1,052 requested frames. The map and reference share horizontal
coordinates and absolute elevations for this flight, so use a zero
`--offset`. The interval includes frame 0 and excludes frame 1052. Missing
online poses count against coverage and recall.

```sh
scene=data/MovingDrone/scenes/estrel
out=outputs/orthotrack-estrel
end=1052
python -m baselines.orthotrack.run "$scene" --prepared --checkout /path/to/orthotrack \
    --python /path/to/orthotrack-env/bin/python --coarse-matcher base --fine-matcher precise \
    --start 0 --end "$end" --output "$out"
python scripts/evaluation/score.py "$out/trajectory.npz" "$scene/reference.npz" \
    --start 0 --end "$end" --offset 0 0 0 > "$out/scores.json"
```

Set `end=180` for a short execution check. For other flights, use the
interval in [flights.json](../configs/flights.json) and the coordinate
offset appropriate for the baseline output.

### Mao et al.

Build VINS-Mono in a ROS 1 workspace after applying [`gravity.patch`](mao/vins_mono/gravity.patch).
Source the workspace and start `roscore` before running the capture command.
Use the ROS Python with `rospy`, NumPy, and OpenCV for `run_ros.sh`. The
prepared input archive contains the heading stream for the map stage.

```sh
scene=data/MovingDrone/scenes/estrel
python -m baselines.mao.run --scene "$scene" --dataset MovingDrone \
    --prepare-vins --output outputs/mao-capture
bash baselines/mao/vins_mono/run_ros.sh outputs/mao-capture
python -m baselines.mao.run --scene "$scene" --capture outputs/mao-capture --output outputs/mao
```

For geographic scoring, pass the first camera elevation in
`benchmark.json` as the vertical component of `--offset`.

### Upstream sources

| Dependency | Revision |
| --- | --- |
| [OrthoTrack](https://github.com/cvg/orthotrack) | `c00d6f66bb053ba353ab6867df8b5e4ab70db6c3` |
| [VidMap](https://github.com/cvg/vidmap) | `51cc4b49e8060b13e1c2b965851c63a5b1d6c2b6` |
| [VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM) | `d4d4ae2ecfaf1101b46e43b770c956407ed79146` |
| [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) | `2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99` |
| [DPVO](https://github.com/princeton-vl/DPVO) | `859bbbfdac6c6185f345003b3c473901fcd13ace` |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | `4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4` |
| [VINS-Mono](https://github.com/HKUST-Aerial-Robotics/VINS-Mono) | `90dabb5ec79946ae42fd2e1e91d4e69aabe1e25d` |

For ORB-SLAM3, apply `orbslam3/ORB_status.patch` to the upstream checkout
before building it, then build the stream executable:

```sh
bash baselines/orbslam3/build.sh /path/to/ORB_SLAM3 /path/to/mono_inertial_stream
```

Build the Kume solver with Ceres 2.2:

```sh
cmake -S baselines/kume -B build/kume
cmake --build build/kume
```

For DROID-SLAM and DPVO, `timing.json` reports odometry and segment alignment
separately. The [method comparison command](../scripts/experiments/README.md#method-comparison-figure-s9)
adds the map keyframe service time when computing the reported rate.
