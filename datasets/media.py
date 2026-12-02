"""Link downloaded files into the prepared flight directory."""

from pathlib import Path


def link(path, target):
    if path.exists():
        return
    if not target.exists():
        raise FileNotFoundError(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def link_maps(scene, media, metadata):
    for entry in metadata["dops"].values():
        path = Path(entry["file"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Expected a scene-relative orthophoto path")
        file = media / path
        if file.is_file():
            link(scene / path, file)
    if not any(
        (scene / entry["file"]).is_file() for entry in metadata["dops"].values()
    ):
        raise FileNotFoundError(f"No benchmark orthophoto for {scene.name} in {media}")
    if (media / "dsm.npz").is_file():
        link(scene / "dsm.npz", media / "dsm.npz")
