"""Assemble UAVScenes images on the original benchmark time grid."""

import json
from pathlib import Path

from .media import link, link_maps


def link_camera_frames(scene, source, count):
    raw = source / f"interval1_{scene.name}"
    index = json.loads((raw / "sampleinfos_interpolated.json").read_text())
    for camera in ("interval1_CAM", "interval1_CAM_LIDAR"):
        if (raw / camera).is_dir():
            break
    else:
        raise FileNotFoundError(f"Extract the UAVScenes camera images under {raw}")
    if sorted(int(record["SortedImageID"]) for record in index) != list(range(count)):
        raise ValueError(
            f"The UAVScenes image index differs from the benchmark in {raw}"
        )
    for record in index:
        frame = int(record["SortedImageID"])
        file = Path(record["OriginalImageName"]).name
        link(scene / "images" / f"{frame:06d}.jpg", raw / camera / file)


def assemble_flight(scene, source):
    media = source / "scenes" / scene.name
    metadata = json.loads((scene / "meta.json").read_text())
    if (media / "images").is_dir():
        link(scene / "images", media / "images")
    elif (source / f"interval1_{scene.name}").is_dir():
        link_camera_frames(scene, source, metadata["num_frames"])
    elif not (scene / "images").is_dir():
        raise FileNotFoundError(f"No UAVScenes images in {source} for {scene.name}")
    link_maps(scene, media, metadata)
