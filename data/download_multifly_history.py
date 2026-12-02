"""Download the 2016 and 2022 Bavarian orthophotos on the native scene grid."""

import argparse
import io
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from PIL import Image


SERVICE = "https://geoservices.bayern.de/od/wms/histdop/v1/histdop"


def download(scene, year):
    path = scene / "meta.json"
    meta = json.loads(path.read_text())
    current = meta["dops"]["current"]
    spacing = float(current["gsd"])
    left, bottom, right, top = np.array(current["bounds"]) + np.tile(meta["map_origin_xy"], 2)
    width = round((right - left) / spacing)
    height = round((top - bottom) / spacing)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    for row in range(0, height, 2048):
        for col in range(0, width, 2048):
            h, w = min(2048, height - row), min(2048, width - col)
            x, y = left + col * spacing, top - row * spacing
            bounds = (x, y - h * spacing, x + w * spacing, y)
            query = urlencode(
                dict(
                    SERVICE="WMS",
                    VERSION="1.1.1",
                    REQUEST="GetMap",
                    LAYERS=f"by_dop_{year}_h",
                    STYLES="",
                    SRS="EPSG:25832",
                    BBOX=",".join(f"{value:.6f}" for value in bounds),
                    WIDTH=w,
                    HEIGHT=h,
                    FORMAT="image/png",
                    TRANSPARENT="TRUE",
                )
            )
            with urlopen(f"{SERVICE}?{query}", timeout=60) as response:
                pixels = np.asarray(Image.open(io.BytesIO(response.read())).convert("RGBA"))
            if pixels.shape != (h, w, 4) or np.any(pixels[..., 3] != 255):
                raise ValueError(
                    f"Historical map coverage is incomplete for {scene.name} in {year}"
                )
            rgb[row : row + h, col : col + w] = pixels[..., :3]
    destination = scene / f"{year}.png"
    Image.fromarray(rgb).save(destination)
    meta["dops"][str(year)] = current | {"file": destination.name, "year": year}
    path.write_text(json.dumps(meta, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--year", type=int, nargs="+", choices=(2016, 2022), default=[2016, 2022])
    args = parser.parse_args()
    for year in args.year:
        download(args.scene, year)


if __name__ == "__main__":
    main()
