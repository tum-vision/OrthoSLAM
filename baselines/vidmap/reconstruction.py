"""Run calibrated VidMap and retain the mapping to original frame IDs."""

import json
from pathlib import Path
import subprocess

from PIL import Image


def reconstruct_video(scene, frames, checkout, python, output):
    image_dir = output / "images"
    camera_dir = image_dir / "cam0"
    camera_dir.mkdir(parents=True, exist_ok=True)
    source = scene.images(include_map=False)
    first_time = scene.stream.time(frames[0])
    size = tuple(round(v / 2) for v in scene.size)
    names = {}
    next_time = first_time
    try:
        for frame in frames:
            timestamp = scene.stream.time(frame)
            if timestamp + 0.005 < next_time:
                continue
            name = f"{timestamp - first_time:010.3f}.jpg"
            names[name] = frame
            image = Image.fromarray(source.frame(frame))
            image.resize(size, Image.Resampling.LANCZOS).save(
                camera_dir / name, quality=95
            )
            next_time += 0.1
            if next_time < timestamp:
                next_time = timestamp + 0.1
    finally:
        source.close()
    if len(names) < 2:
        raise ValueError("VidMap needs at least two camera images")
    K = scene.K
    parameters = [K[0, 0] / 2, K[1, 1] / 2, (K[0, 2] - 0.5) / 2, (K[1, 2] - 0.5) / 2]
    calibration = f"frontend.rig.cameras=[{{camera_model_name:PINHOLE,camera_params:{json.dumps(parameters)}}}]"
    (output / "frame_ids.json").write_text(json.dumps(names, indent=2) + "\n")
    pipeline = output / "vidmap"
    subprocess.run(
        [
            python,
            "-m",
            "vidmap.run",
            "--input_data",
            str(image_dir),
            "--output",
            str(pipeline),
            "--frontend-conf",
            "calib/base",
            "--mapping-conf",
            "calib/base",
            calibration,
        ],
        check=True,
        cwd=checkout,
    )
    return pipeline / "rec", image_dir, lambda name: names[Path(name).name]
