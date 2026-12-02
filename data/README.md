# Data preparation

## Reproduce the paper

Use the flight list in [`configs/flights.json`](../configs/flights.json) to
choose the downloads. The [prepared benchmark inputs](https://github.com/tum-vision/OrthoSLAM/releases/download/benchmark-maps-v1/orthoslam-prepared-inputs-with-startup.tar.gz)
supply the camera calibration, sensor streams, first-frame map matches,
scoring trajectories, and reconstruction reference grids for all 36 flights.
Download the [map archives](https://github.com/tum-vision/OrthoSLAM/releases/tag/benchmark-maps-v1)
for UAVScenes and MultiFly, then verify the extracted files before adding
the original media. See [map sources and licenses](LICENSES.md).

```sh
tar -xzf /path/to/orthoslam-prepared-inputs-with-startup.tar.gz -C data
tar -xzf /path/to/orthoslam-uavscenes-maps.tar.gz -C data
tar -xzf /path/to/orthoslam-multifly-maps.tar.gz -C data
python -m datasets.verify data
```

### MovingDrone

Use the `MovingDrone` downloader from the OrthoTrack checkout. Enable both
map products and download the flights listed in `configs/flights.json`. The
downloaded directory contains `scenes/<flight>/video.mp4`, `dop/`, and
`dsm.npz`. [MovingDrone download guide](https://github.com/cvg/orthotrack/blob/main/dataset/movingdrone.md)

For one flight, run this from the OrthoTrack checkout with its dependencies installed.

```sh
PYTHONPATH=. python -c 'from dataset.MovingDrone import MovingDrone; MovingDrone(dataset_dir="/path/to/MovingDrone", sequences=["estrel"], predownload=True, load_dop=True, load_dsm=True)'
```

Then run this from the OrthoSLAM checkout.

```sh
python -m datasets.assemble MovingDrone /path/to/MovingDrone data --scene estrel
```

### UAVScenes

Extract the RGB camera images and `sampleinfos_interpolated.json` under
`UAVScenes/interval1_<flight>/`. The assembly script uses `SortedImageID` to
link the original images in benchmark order. The prepared inputs already
contain the MARS-LVIG sensor streams, so the raw ROS recordings are optional
for OrthoSLAM evaluation. [UAVScenes downloads](https://github.com/sijieaaa/UAVScenes)

The UAVScenes map archive supplies the benchmark orthophoto and surface
model crops under `data/UAVScenes/scenes/<flight>/`. The dataset camera
archives supply the flight images.

```sh
python -m datasets.assemble UAVScenes /path/to/UAVScenes data --scene HKairport02
```

### MultiFly

Download and extract the flight archives alongside `calibration.json`.
The MultiFly map archive supplies the exact DOP and DSM crops. To recreate
the current crops from the provider tiles, put the overlapping 1 km
DOP20 RGB and DOM20 GeoTIFFs in `dop/` and `dsm/` at the MultiFly root,
using `32<E_km>_<N_km>.tif` and `32<E_km>_<N_km>_20_DOM.tif`. Assembly
uses the archive maps when present and otherwise mosaics and crops the tiles.
[MultiFly downloads](https://github.com/markus-42/multifly),
[Bavarian geodata](https://geodaten.bayern.de/opengeodata/)

```sh
python -m datasets.assemble MultiFly /path/to/multifly data --scene scene_2_50m
```

The MultiFly archive includes the historical DOPs for Table 6. Fetch them
from the source after preparing the current orthophoto if needed.

```sh
python data/download_multifly_history.py data/MultiFly/scenes/scene_2_50m
```

The script requests the same footprint at each date. Bayerische
Vermessungsverwaltung provides the imagery under CC BY 4.0.

### All flights and delayed startup

Omit `--scene` from `datasets.assemble` to prepare all flights in the
extracted bundle. The [experiment guide](../scripts/experiments/README.md)
gives the commands for scoring and running individual studies.
`datasets.assemble` prepares the imagery and maps. The benchmark archive
already contains the calibrated sensor streams and scoring references.

The map archives put the original retrieval raster next to `startup.json`
and `startup_sensors.npz` for the delayed-start runs in Table 7.
`startup.json` records its bounds and digest.

MultiFly ORB-SLAM3 map alignment also uses the orthophoto specified in
`startup.json` from the MultiFly map archive.

## Custom scene format

```text
my-flight/
  video.mp4                 # or images/000000.jpg, images/000001.jpg, ...
  intrinsics.json
  meta.json
  dop/orthophoto.png
  sensors.npz
```

Use `intrinsics.json` with `width`, `height`, `fx`, `fy`, `cx`, and `cy`
in original image pixels. Create `meta.json` with the image `width`, `height`,
and `frame_rate`. An optional `rectification.json` can describe a rectified
pinhole grid using `raw_K`, `raw_distortion`, `rectified_K`, `width`, and
`height`. The DOP has square north-up pixels. Prepare it from a projected
GeoTIFF and generate the sensor file as follows:

```sh
python -m datasets.prepare_map map.tif data/my-flight
python -m datasets.prepare_sensors camera.csv imu.csv imu_calibration.json \
    data/my-flight/sensors.npz
```

`camera.csv` has `frame,time,altitude` and `imu.csv` has
`time,gx,gy,gz,ax,ay,az`. Use one clock in seconds. IMU samples must cover the
camera interval. Gyroscope readings are in radians per second and accelerometer
specific force is in meters per second squared. Altitude readings are in meters
and are differenced at startup. Omit the column and use `--altitude-sigma 0`
when altitude is unavailable.

See the [inference guide](../scripts/inference/README.md) for the calibration
format and direct DJI inputs.
