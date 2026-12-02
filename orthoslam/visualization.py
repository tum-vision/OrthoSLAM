"""Export a map overlay and a local-frame 3D visualization."""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw


def map_pixels(images, xy):
    return (xy - [images.left, images.top]) * [1 / images.gsd, -1 / images.gsd] - 0.5


def export_visualizations(directory, images, result, K, size):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    placed = np.isfinite(result["causal_C"]).all(axis=1)
    if not placed.any():
        return
    frames = result["frames"][placed]
    path = map_pixels(images, result["causal_C"][placed, :2])
    width, height = images.dop.shape[1::-1]
    pad = round(50 / images.gsd)
    lo = np.maximum(np.floor(path.min(axis=0)).astype(int) - pad, 0)
    hi = np.minimum(np.ceil(path.max(axis=0)).astype(int) + pad + 1, [width, height])
    if np.any(hi <= lo):
        lo, hi = np.array([0, 0]), np.array([width, height])
    x0, y0 = lo
    x1, y1 = hi
    overlay = Image.fromarray(images.dop[y0:y1, x0:x1])
    overlay.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    path = (path - lo) * (np.asarray(overlay.size) / (hi - lo))
    draw = ImageDraw.Draw(overlay)
    for segment in np.split(path, np.flatnonzero(np.diff(frames) > 1) + 1):
        if len(segment) > 1:
            draw.line(list(map(tuple, segment)), fill=(255, 181, 46), width=4)
    for point, color in ((path[0], "lime"), (path[-1], "red")):
        x, y = point
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
    overlay.save(directory / "trajectory.png")

    valid = np.isfinite(result["points"]).all(axis=1) & (
        result["triangulated"] | result["anchored"]
    )
    points = result["points"][valid]
    pixel = np.rint(map_pixels(images, points[:, :2])).astype(int)
    width, height = images.dop.shape[1::-1]
    inside = ((pixel >= 0) & (pixel < [width, height])).all(axis=1)
    rgb = np.full((len(points), 3), 175, dtype=np.uint8)
    rgb[inside] = images.dop[pixel[inside, 1], pixel[inside, 0]]

    origin = result["C"][0]
    vertices = [points - origin, result["C"] - origin]
    colors = [rgb, np.tile([255, 180, 40], (len(result["C"]), 1))]
    edges = [
        (len(points) + i, len(points) + i + 1)
        for i in range(len(result["C"]) - 1)
        if result["frames"][i + 1] == result["frames"][i] + 1
    ]
    offset = len(points) + len(result["C"])
    width, height = size
    rays = (
        np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])
        @ np.linalg.inv(K).T
    )
    key_indices = np.flatnonzero(np.isin(result["frames"], result["keyframes"]))
    for index in key_indices[:: max(1, len(key_indices) // 40)]:
        corners = result["C"][index] - origin + 2 * rays @ result["R"][index].T
        vertices.append(corners)
        colors.append(np.tile([255, 180, 40], (4, 1)))
        for i in range(4):
            edges.append((len(points) + index, offset + i))
            edges.append((offset + i, offset + (i + 1) % 4))
        offset += 4

    vertex = np.concatenate(vertices)
    with (directory / "map.ply").open("w") as file:
        file.write("ply\nformat ascii 1.0\n")
        file.write(f"element vertex {len(vertex)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        file.write(
            f"element edge {len(edges)}\nproperty int vertex1\nproperty int vertex2\nend_header\n"
        )
        np.savetxt(file, np.c_[vertex, np.concatenate(colors)], fmt="%.5f %.5f %.5f %d %d %d")
        if edges:
            np.savetxt(file, edges, fmt="%d")
    (directory / "map_origin.json").write_text(json.dumps({"origin": origin.tolist()}) + "\n")
