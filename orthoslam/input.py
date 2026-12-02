"""Load portable scene inputs, independently of the evaluation reference."""

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .images import SceneImages, read_raster
from .reference_maps import GridSurface, MapCondition, ReferenceSurface
from .sensor_stream import SensorStream


def camera_matrix(intrinsics):
    return np.array(
        [
            [intrinsics["fx"], 0.0, intrinsics["cx"]],
            [0.0, intrinsics["fy"], intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ]
    )


class RectifiedImages:
    """Convert raw camera frames to the calibrated pinhole image grid."""

    def __init__(self, source, spec, K, size, map_type=cv2.CV_16SC2):
        self.source = source
        self.size = tuple(size)
        if self.size != (spec["width"], spec["height"]):
            raise ValueError("Rectification and camera dimensions differ")
        if not np.allclose(K, spec["rectified_K"], rtol=0, atol=1e-10):
            raise ValueError("Rectification and camera intrinsics differ")
        self.maps = cv2.initUndistortRectifyMap(
            np.asarray(spec["raw_K"]),
            np.asarray(spec["raw_distortion"]),
            np.eye(3),
            K,
            self.size,
            map_type,
        )

    def __getattr__(self, name):
        return getattr(self.source, name)

    def frame(self, index):
        image = self.source.frame(index)
        if image.shape[1::-1] != self.size:
            raise ValueError("Raw image dimensions differ from camera calibration")
        return cv2.remap(image, *self.maps, interpolation=cv2.INTER_LINEAR)


def load_arrays(file):
    with np.load(file, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def load_surface(path, condition=None, *, map_crs=None):
    if Path(path).suffix.lower() == ".npz":
        data = load_arrays(path)
        heights, bounds, spacing = data["height"], data["bounds"], float(data["gsd"])
    else:
        heights, bounds, spacing, crs = read_raster(path, color=False)
        if map_crs is not None and map_crs != crs:
            raise ValueError(
                "The DOP and DSM must use the same projected coordinate system"
            )
    grid = GridSurface(heights, bounds, spacing)
    return ReferenceSurface(grid, MapCondition(**condition)) if condition else grid


def load_prior(path):
    spec = json.loads(Path(path).read_text())
    return pose_fields(spec["R"], spec["xy"], spec["agl"])


def pose_fields(rotation, center, agl):
    rotation = np.asarray(rotation, dtype=float)
    center = np.asarray(center, dtype=float)
    agl = float(agl)
    if (
        rotation.shape != (3, 3)
        or center.shape != (2,)
        or not np.isfinite(center).all()
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1)
        or not np.isfinite(agl)
        or agl <= 0
    ):
        raise ValueError("Invalid camera rotation, horizontal position, or crop height")
    return rotation, center, agl


def prior_from_heading(stream, frame, xy, heading, agl):
    # Heading is the angle of camera +x from world +x, counterclockwise.
    tilt = stream.gravity_attitude(frame)
    yaw = np.arctan2(tilt[1, 0], tilt[0, 0])
    rotation = (
        Rotation.from_rotvec([0.0, 0.0, np.radians(heading) - yaw]).as_matrix() @ tilt
    )
    return rotation, np.asarray(xy, dtype=float), float(agl)


class Scene:
    def __init__(self, root, sensor_path=None, calibration=None):
        self.root = Path(root)
        meta = json.loads((self.root / "meta.json").read_text())
        intrinsics = json.loads((self.root / "intrinsics.json").read_text())
        self.K = camera_matrix(intrinsics)
        self.size = (
            int(intrinsics.get("width", meta["width"])),
            int(intrinsics.get("height", meta["height"])),
        )
        self.stream = SensorStream.load(sensor_path or self.root / "sensors.npz")
        self.calibration = (
            Path(calibration) if calibration else self.root / "rectification.json"
        )

    def images(
        self, kind="true", year=None, *, include_map=True, map_type=cv2.CV_16SC2
    ):
        source = SceneImages(self.root, kind, year, include_map=include_map)
        return self.rectify(source, map_type)

    def rectify(self, source, map_type=cv2.CV_16SC2):
        if self.calibration is not None and self.calibration.is_file():
            spec = json.loads(self.calibration.read_text())
            return RectifiedImages(source, spec, self.K, self.size, map_type)
        return source


class VideoScene(Scene):
    """An unbundled video, orthophoto, and calibrated sensor stream."""

    def __init__(self, video, dop, intrinsics, stream, calibration=None):
        self.frame_count, _, size = video_info(video)
        spec = json.loads(Path(intrinsics).read_text())
        self.K = camera_matrix(spec)
        self.size = size
        if (
            tuple(spec.get(key, value) for key, value in zip(("width", "height"), size))
            != size
        ):
            raise ValueError("Video dimensions differ from the camera intrinsics")
        if not np.isfinite(self.K).all() or np.any(np.diag(self.K)[:2] <= 0):
            raise ValueError("Camera intrinsics must have positive focal lengths")
        self.video = Path(video)
        self.dop = Path(dop)
        self.root = self.video.parent
        self.stream = stream
        self.calibration = Path(calibration) if calibration else None

    def images(
        self, kind="true", year=None, *, include_map=True, map_type=cv2.CV_16SC2
    ):
        source = SceneImages(
            self.root, include_map=include_map, video=self.video, dop=self.dop
        )
        return self.rectify(source, map_type)


def video_info(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise OSError(f"Could not open video: {path}")
        count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video.get(cv2.CAP_PROP_FPS)
        size = (
            int(video.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        if count < 2 or min(size) <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(
                f"Could not read video dimensions, length, or rate: {path}"
            )
        return count, fps, size
    finally:
        video.release()
