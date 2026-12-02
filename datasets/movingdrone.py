"""Assemble the published MovingDrone videos and map crops."""

import json

from .media import link, link_maps


def assemble_flight(scene, source):
    media = source / "scenes" / scene.name
    metadata = json.loads((scene / "meta.json").read_text())
    if (media / "video.mp4").is_file():
        link(scene / "video.mp4", media / "video.mp4")
    else:
        link(scene / "images", media / "images")
    link_maps(scene, media, metadata)
