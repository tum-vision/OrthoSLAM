# Reproduce the experiments

Run from the repository root after installing the package and linking the
[benchmark data](../../data/README.md). The flight list, requested frame
intervals and per-flight causal scores from Table S1 are in `configs/flights.json`.

## Localization and ablations

```sh
python scripts/experiments/run.py localization --data data --output outputs/localization
python scripts/experiments/run.py dsm --data data --output outputs/with-dsm
python scripts/experiments/studies.py sensors --data data --output outputs/sensors
python scripts/experiments/studies.py map-constraints --data data --output outputs/map-factors
python scripts/experiments/studies.py map-quality --data data --output outputs/map-quality
python scripts/experiments/studies.py sensitivity --data data --output outputs/sensitivity
```

Use `--dataset` or `--scene` to select flights. The sensor, map-factor and DOP
date/resolution studies use the same first-frame map observations and pose
across their paired configurations. The DSM perturbations start with the
modified DSM. The two attitude perturbations use the DSM-free setup.

The pose scorer uses the whole requested interval. Missing poses count
against recall and coverage. XY and ATE cohort means include the flights
with at least 80% coverage and at most 100 m ATE. Recall and AUC average all
requested flights.

## Map retrieval

Install the retrieval dependencies and matching weights from
[checkpoints](../../checkpoints/README.md). The search range is a dataset-level
tile scale range. The index is shared by runs using the same map and camera.

```sh
python -m pip install -e '.[retrieval]'
python scripts/install_roma.py
python checkpoints/fetch.py dinov2 roma
python scripts/experiments/startup.py data/MovingDrone/scenes/estrel \
    --dop-year 2025 --agl-range 150 800 --index outputs/dop-index --output outputs/retrieved
```

Other scale ranges are 45–150 m for UAVScenes and 30–60 m for MultiFly.
Choose the benchmark start frame explicitly for MultiFly with `--start 50`.
Use `--index-only` to prepare the reference map before querying it.

For the delayed arm of Table 7, use the prepared map and sensor streams.
Omit `--end` for the full flight. Frames before map alignment are missing
from the causal trajectory, so they count against recall.

```sh
scene=data/UAVScenes/scenes/HKairport02
python scripts/experiments/startup.py "$scene" --strategy delayed --benchmark-inputs \
    --index outputs/dop-index --output outputs/delayed --end 80 --score
```

Table 7 uses delayed VIO startup on UAVScenes and MultiFly and first-frame
retrieval on MovingDrone. The prior-assisted arm uses the Table 3 causal
trajectory. Compare dataset aggregates against the published results in
[initialization.csv](../../outputs/paper/initialization.csv). `--score`
writes the pose metrics for the requested interval using the prepared
map-to-reference offset.

## Reconstruction

Use PyCOLMAP 4.2.1 with CUDA support. Some wheel builds provide CPU SfM only.
You can check the active build with
`python -c 'import pycolmap; print(pycolmap.has_cuda)'`.
For more than 300 images, supply the COLMAP
`vocab_tree_faiss_flickr100K_words32K.bin` vocabulary with `--vocabulary`.

```sh
scene=data/MovingDrone/scenes/estrel
python scripts/experiments/reconstruction.py "$scene" --dense --output outputs/colmap
python scripts/experiments/reconstruction.py "$scene" --sfm outputs/colmap \
    --trajectory outputs/estrel/MovingDrone/estrel/trajectory.npz \
    --dense --output outputs/orthoslam-mvs
```

Both runs use the same images and MVS source-view policy. The OrthoSLAM run
uses fixed refined poses. Use the height offset in the scene's
`reconstruction.json` when scoring outputs in the camera-height frame:

```sh
python scripts/evaluation/height.py outputs/estrel/MovingDrone/estrel/trajectory.npz \
    "$scene/reconstruction.json" "$scene/height_reference.npz" --offset 0 0 CAMERA_ELEVATION
```

Use the same conversion for the dense cloud, or give the offset during
reconstruction and score the resulting cloud directly. For MultiFly the
descriptor also contains the translation between scene-local and reference
XY. For COLMAP, align its reconstructed points to the map before scoring
height. See [baseline alignment](../../baselines/README.md).

## Runtime

```sh
python scripts/experiments/studies.py runtime --data data --output outputs/runtime
python scripts/evaluation/runtime.py outputs/runtime/sync
python scripts/evaluation/runtime.py outputs/runtime/async
```

The reported throughput excludes initialization and includes draining queued
work. Asynchronous mode uses a ten-frame queue and rejects new frames when
it fills.

### Reduced resources (Table S7)

Use one reserved NVIDIA A40 and an allocation with four physical CPU cores.
Set up [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/latest/appendix-common-tasks.html#starting-and-stopping-mps-on-linux)
for the allocated GPU. The following starts an allocation-local daemon.
Replace `GPU-...` with the UUID of your assigned GPU. If your cluster
provides MPS, use its client environment and run the Python command there.

```sh
(
    set -e
    gpu=GPU-...
    mps_dir=$(mktemp -d)
    export CUDA_MPS_PIPE_DIRECTORY="$mps_dir/pipe"
    export CUDA_MPS_LOG_DIRECTORY="$mps_dir/log"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    CUDA_VISIBLE_DEVICES="$gpu" nvidia-cuda-mps-control -d
    trap 'printf "quit\n" | nvidia-cuda-mps-control' EXIT
    env -u CUDA_VISIBLE_DEVICES python scripts/experiments/runtime.py resources \
        --data data --output outputs/runtime-resources \
        --orthotrack /path/to/orthotrack --orthotrack-python /path/to/orthotrack-env/bin/python
)
```

The runner uses the full `estrel` flight. It pins the requested number of
physical cores and checks the effective GPU SM count at each reduced MPS
limit. It warms up each method once per setting and takes the median of
three end-to-end runs, including initialization. The default settings are
four cores at 100%, 25%, and 10% MPS, and two cores at 100% MPS.
Use `--profile 4-25 --limit 32 --repeats 1` for a short check.

### Method comparison (Figure S9)

Use one A40 at full compute and four physical CPU cores. Set up the upstream environments
and weights in the [baseline guide](../../baselines/README.md). The
DROID-SLAM and DPVO Python options default to the active interpreter.

```sh
python scripts/experiments/runtime.py compare \
    --data data --output outputs/runtime-methods \
    --orthotrack /path/to/orthotrack --orthotrack-python /path/to/orthotrack-env/bin/python \
    --droid-slam /path/to/DROID-SLAM --droid-slam-python /path/to/droid-env/bin/python \
    --droid-slam-checkpoint /path/to/droid.pth \
    --dpvo /path/to/DPVO --dpvo-python /path/to/dpvo-env/bin/python \
    --dpvo-checkpoint /path/to/dpvo.pth
```

The script averages per-flight input frames per second over the ten
MovingDrone flights. It uses end-to-end times for synchronous OrthoSLAM
with a DSM and OrthoTrack Precise. DROID-SLAM and DPVO use the same Turbo
anchors. Their reported time adds the upstream `processing_time` of
successful map keyframes and the segment alignment time to the odometry
time. The summary stores the published Table 3 accuracy values alongside
the measured rates. Use `--scene estrel --limit 180` for a short check.

Both commands write individual logs and a `summary.json` under the
specified output directory. Use a new directory for another measurement.

## Orientation and map tracks

The supplementary orientation and landing analyses use the causal poses
and map-track counts saved in the flight trajectory.

```sh
python scripts/evaluation/orientation_and_tracking.py /path/to/trajectory.npz \
    --reference /path/to/reference.npz
```

This reports the median landmark height variation, the median tilt and
yaw errors, and intervals without map tracks. Omit `--reference` to report
only the map and tracking statistics.
