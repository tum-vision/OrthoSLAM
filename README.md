<div align="center">

<p>
  <img src="assets/orthoslam-animated.svg" width="210" alt="A drone revisits a landmark and refines its height above an orthophoto.">
</p>

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/orthoSLAM-wordmark-video-dark.webp">
    <img src="assets/orthoSLAM-wordmark-video-light.webp" width="440" height="91" alt="OrthoSLAM">
  </picture>
</p>

<h1>Aerial Localization and Mapping without a Surface Model</h1>

<p>
  <a href="https://tum-vision.github.io/OrthoSLAM/"><img src="assets/badges/project.svg" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.04261"><img src="assets/badges/paper.svg" alt="Paper"></a>
  <a href="https://tum-vision.github.io/OrthoSLAM/#video"><img src="assets/badges/video.svg" alt="Video"></a>
  <a href="data/README.md"><img src="assets/badges/datasets.svg" alt="Datasets"></a>
  <a href="LICENSE"><img src="assets/badges/license.svg" alt="BSD 3-Clause software license"></a>
</p>

<p>
  <a href="https://ussaema.github.io/">Oussema Dhaouadi</a><sup>1,2*</sup>,
  <a href="https://dominikmuhle.github.io/">Dominik Muhle</a><sup>1,2*</sup>,
  <a href="https://www.linkedin.com/in/nick-alexander-huebner/">Nick Alexander Hübner</a><sup>1</sup>,<br>
  <a href="https://markus-42.github.io/">Markus Gross</a><sup>1,2</sup>,
  <a href="https://cvg.cit.tum.de/members/cremers">Daniel Cremers</a><sup>1,2</sup>
</p>

<p><small>* equal contribution</small></p>

<p>
  <sup>1</sup>&nbsp;<a href="https://www.tum.de/en/"><img src="assets/tum.svg" width="54" height="28" alt="Technical University of Munich"></a>
  &nbsp;&nbsp;&nbsp;
  <sup>2</sup>&nbsp;<a href="https://mcml.ai/#gh-light-mode-only"><img src="assets/mcml.svg" width="144" alt="Munich Center for Machine Learning"></a><a href="https://mcml.ai/#gh-dark-mode-only"><img src="assets/mcml-dark.png" width="144" alt="Munich Center for Machine Learning"></a>
</p>

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/teaser-dark-animated.svg">
    <img src="assets/teaser-light-animated.svg" width="620" alt="A drone flies left to right as camera frustums and sparse 3D landmarks appear above the UAVScenes HKisland01 orthophoto.">
  </picture>
</p>

OrthoSLAM estimates a georeferenced camera trajectory and sparse 3D landmarks
from video, onboard inertial and relative-altitude measurements, and a digital
orthophoto (DOP). The orthophoto anchors landmarks horizontally. A sliding-window
optimizer uses repeated views to estimate their heights along with the camera
poses. A digital surface model (DSM) is optional.

## Results

Causal poses without a DSM from Table 3. The horizontal error is the mean of
the per-flight medians. Joint pose recall requires position and rotation errors
below 5 m and 5°, respectively.

| Dataset | Flights | Horizontal error | Joint pose recall |
| --- | ---: | ---: | ---: |
| UAVScenes | 18 | 1.08 m | 97.3% |
| MovingDrone | 10 | 1.31 m | 97.6% |
| MultiFly | 8 | 1.03 m | 97.3% |

## Install

Use Linux, Python 3.10, and a CUDA-capable GPU. Install Eigen 3.4, OpenCV,
TBB, CMake, and a C++17 compiler. On Ubuntu 22.04:

```sh
sudo apt install build-essential cmake git libeigen3-dev libopencv-dev libtbb-dev
git clone --branch main --single-branch https://github.com/tum-vision/OrthoSLAM.git
cd OrthoSLAM
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[build,maps]'
python -m pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'flexglue @ git+https://github.com/cvg/FlexGlue.git@c6cbc7a933bb70ab58608e8835d99b6cc4adca1a'
bash scripts/build_cpp.sh
python checkpoints/fetch.py flexglue
```

The C++ build runs three tests. If OpenCV is installed in multiple
environments, pass its CMake directory to the build script with
`-DOpenCV_DIR=/path/to/opencv4`. See [checkpoints](checkpoints/README.md) for
the other model weights and [datasets](data/README.md) for scene preparation.

## Run on your own flight

Run directly on a video, calibrated camera, and north-up orthophoto GeoTIFF.
This example reads the IMU and altitude from a DJI Onboard SDK bag and starts
by retrieving the map location. Install the retrieval weights and the
`dji` and `retrieval` extras first.

```sh
python -m pip install -e '.[dji,retrieval]'
python scripts/install_roma.py
python checkpoints/fetch.py dinov2 roma
python scripts/inference/run.py --video flight.mp4 --intrinsics camera.json \
    --dop orthophoto.tif --dji-bag flight.bag --imu-calibration imu.json \
    --camera-times frame_times.csv --agl-range 40 120 --output outputs/my-flight
```

Use `--first-pose first_pose.json` in place of `--agl-range` if the first
camera pose is known. With a coarse starting estimate, use `--prior prior.json`
or `--xy 500120 5326100 --heading 90 --agl 80`. A prepared scene folder is
also supported as the positional argument.

The [inference guide](scripts/inference/README.md) covers DJI subtitles,
camera and IMU calibration, the optional surface model, and the 2D and 3D
outputs.

## Evaluate on the paper flights

Follow the [download and preprocessing guide](data/README.md) to prepare the
datasets. See the [published tables](outputs/README.md) to compare runs.
Start with one full MovingDrone flight:

```sh
python scripts/experiments/run.py localization --data data \
    --dataset MovingDrone --scene estrel --visualize --output outputs/estrel
```

Each flight writes two trajectory streams, scores, and timing measurements.
The benchmark script compares causal scores against the per-flight values
from Table S1 in `configs/flights.json`. The `--limit` option is useful
for a short execution check.

| Study | Command under `scripts/` |
| --- | --- |
| Georeferenced trajectories, main Table 3 and supplement Table S1 | `experiments/run.py localization` or `experiments/run.py dsm` |
| Continuing sensors, main Table 5 | `experiments/studies.py sensors` |
| Orthophoto date and resolution, main Table 6 | `experiments/studies.py map-quality` |
| First-frame retrieval and delayed VIO startup, main Table 7 | `experiments/startup.py` |
| Continuing map factors, supplement Table S2 | `experiments/studies.py map-constraints` |
| DSM and attitude perturbations, supplement Tables S3 and S4 | `experiments/studies.py sensitivity` |
| Throughput and component timing, supplement Tables S5 and S6 | `experiments/studies.py runtime`, then `evaluation/runtime.py` |
| Reduced resources and method timing, supplement Table S7 and Fig. S9 | `experiments/runtime.py resources` or `experiments/runtime.py compare` |
| Sparse and dense height metrics, main Table 4 | `experiments/reconstruction.py` and `evaluation/height.py` |
| Synthetic tilt checks, supplement Section A | `experiments/check_geometry.py` |
| Published comparison methods | See [baselines](baselines/README.md) |

The [experiment guide](scripts/experiments/README.md) describes the remaining
inputs and flags. Fresh scores can vary across runs and environments.

## Code layout

| Location | Role |
| --- | --- |
| [orthoslam/input.py](orthoslam/input.py) | Camera, video, map, and sensor inputs |
| [orthoslam/retrieval/](orthoslam/retrieval/) | Orthophoto retrieval and first-pose estimation |
| [orthoslam/matching.py](orthoslam/matching.py) | Pose-guided crops and image-to-orthophoto matches |
| [orthoslam/pose_estimator.py](orthoslam/pose_estimator.py) | Per-frame control and estimator settings |
| [orthoslam/cpp/](orthoslam/cpp/) | Feature tracking and sliding-window optimization used by the Python estimator |
| [baselines/](baselines/) | One folder per comparison method |
| [checkpoints/](checkpoints/) | Published model weights and download links |
| [data/](data/) and [datasets/](datasets/) | Dataset downloads, map licenses, and preparation code |
| [configs/](configs/) | Flight intervals and study selections |
| [scripts/](scripts/) | Inference, experiments, and evaluation |

## Citation

```bibtex
@misc{dhaouadiOrthoslam,
  title         = {{OrthoSLAM}: Aerial Localization and Mapping without a Surface Model},
  author        = {Dhaouadi, Oussema and Muhle, Dominik and H{\"u}bner, Nick Alexander and
                   Gross, Markus and Cremers, Daniel},
  year          = {2026},
  eprint        = {2612.04261},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## License

The OrthoSLAM source code is released under the [BSD 3-Clause License](LICENSE).
The [license file](LICENSE) includes the original notice for the parts adapted
from [Basalt](https://github.com/VladyslavUsenko/basalt).
Dataset and map terms are documented in [data/LICENSES.md](data/LICENSES.md).
