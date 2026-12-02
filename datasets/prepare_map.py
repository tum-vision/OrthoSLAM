"""Prepare a north-up orthophoto or surface model in the scene map frame."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def resample_dop(pixels, spacing, target_spacing):
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling

    if not 0 < spacing <= target_spacing:
        raise ValueError("Target spacing must be at least the native spacing")
    h, w = pixels.shape[:2]
    out = np.zeros(
        (
            3,
            int(np.ceil(h * spacing / target_spacing)),
            int(np.ceil(w * spacing / target_spacing)),
        ),
        dtype=np.uint8,
    )
    origin_y = h * spacing
    reproject(
        np.moveaxis(pixels, -1, 0),
        out,
        src_transform=from_origin(0, origin_y, spacing, spacing),
        dst_transform=from_origin(0, origin_y, target_spacing, target_spacing),
        src_crs="EPSG:25832",
        dst_crs="EPSG:25832",
        resampling=Resampling.average,
        num_threads=1,
        init_dest_nodata=True,
    )
    return np.ascontiguousarray(np.moveaxis(out, 0, -1)), target_spacing


def prepare(source, scene, name, origin, year, true_dop, dsm):
    import rasterio

    with rasterio.open(source) as raster:
        transform = raster.transform
        if (
            not raster.crs
            or not raster.crs.is_projected
            or raster.crs.linear_units_factor[1] != 1
            or transform.b != 0
            or transform.d != 0
            or transform.a <= 0
            or not np.isclose(transform.a, -transform.e)
        ):
            raise ValueError(
                "Expected a north-up raster with square cells in a projected meter CRS"
            )
        bounds = np.asarray(raster.bounds) - np.tile(origin, 2)
        spacing = transform.a
        if dsm:
            height = raster.read(1, masked=True).astype(np.float32).filled(np.nan)
        else:
            pixels = raster.read([1, 2, 3])
            if pixels.dtype != np.uint8:
                raise ValueError("Expected an 8-bit RGB orthophoto")
    scene.mkdir(parents=True, exist_ok=True)
    if dsm:
        np.savez_compressed(
            scene / "dsm.npz", height=height, bounds=bounds, gsd=spacing
        )
        return
    meta_path = scene / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            "Create scene meta.json with camera dimensions before adding maps"
        )
    metadata = json.loads(meta_path.read_text())
    name = Path(name).stem
    path = f"dop/{name}.png"
    (scene / "dop").mkdir(exist_ok=True)
    Image.fromarray(np.moveaxis(pixels, 0, -1)).save(scene / path)
    metadata.setdefault("dops", {})[name] = dict(
        file=path,
        year=year,
        gsd=spacing,
        bounds=bounds.tolist(),
        is_truedop=true_dop,
    )
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--name", default="orthophoto")
    parser.add_argument("--origin", type=float, nargs=2, default=(0, 0))
    parser.add_argument("--year", type=int, default=0)
    parser.add_argument("--true-dop", action="store_true")
    parser.add_argument("--dsm", action="store_true")
    args = parser.parse_args()
    prepare(
        args.source,
        args.scene,
        args.name,
        args.origin,
        args.year,
        args.true_dop,
        args.dsm,
    )


if __name__ == "__main__":
    main()
