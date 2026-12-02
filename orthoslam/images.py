"""Read calibrated footage and north-up raster maps."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def read_raster(path, *, color):
    import rasterio

    with rasterio.open(path) as raster:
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
                f"Expected a north-up raster with square cells in a projected meter CRS: {path}"
            )
        if color:
            pixels = raster.read([1, 2, 3])
            if pixels.dtype != np.uint8:
                raise ValueError(f"Expected an 8-bit RGB orthophoto: {path}")
            pixels = np.moveaxis(pixels, 0, -1)
        else:
            pixels = raster.read(1, masked=True).astype(np.float32).filled(np.nan)
        return pixels, np.asarray(raster.bounds), transform.a, raster.crs


class SceneImages:
    """Frames + DOP of one scene. DOP shares the DSM grid (bounds, gsd)."""

    def __init__(
        self,
        root: Path,
        dop_kind="true",
        dop_year=None,
        *,
        include_map=True,
        video=None,
        dop=None,
    ):
        self.root = Path(root)
        self.video = self.root / "video.mp4" if video is None else Path(video)
        meta = (
            json.loads((self.root / "meta.json").read_text()) if video is None else {}
        )
        self.image_source_dir = (
            Path(meta["image_source_dir"]) if "image_source_dir" in meta else None
        )
        self.image_ext = meta.get("image_ext", ".jpg")
        if dop is not None and include_map:
            self.dop, bounds, self.gsd, self.crs = read_raster(dop, color=True)
            self.left, self.bottom, self.right, self.top = bounds
        elif include_map:
            from .reference_maps import select_dop

            e = select_dop(meta, dop_kind, dop_year)
            self.load_orthophoto(self.root / e["file"], e["bounds"], e["gsd"])
        self.use_numbered_images = video is None
        self._cap = None
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self._cap_next = 0
        self._last = None
        self._prefetched = {}
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._lock = threading.Lock()

    def load_orthophoto(self, path, bounds, gsd, *, sha256=None):
        if sha256 is not None:
            digest = hashlib.sha256()
            with path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != sha256:
                raise ValueError(f"Orthophoto does not match the prepared map: {path}")
        with Image.open(path) as image:
            self.dop = np.asarray(image.convert("RGB"))
        self.left, self.bottom, self.right, self.top = bounds
        self.gsd = float(gsd)

    def frame(self, i):
        """Frame i as RGB. Decoding is sequential where possible (a seek re-decodes from the previous
        GOP keyframe, ~0.4 s per frame on 1080p H.264) and the next frame at the current stride is
        prefetched on a worker thread, so a sequential pass hides image I/O behind the estimator."""
        i = int(i)
        fut = self._prefetched.pop(i, None)
        img = fut.result() if fut is not None else self._decode(i)
        for k in list(self._prefetched):  # drop prefetches the caller skipped past
            if k < i:
                self._prefetched.pop(k).result()
        stride = i - self._last if self._last is not None else 1
        self._last = i
        if stride > 0 and (i + stride) not in self._prefetched:
            self._prefetched[i + stride] = self._pool.submit(self._decode, i + stride)
        return img

    def _decode(self, i):
        img_path = (
            (self.image_source_dir / f"{i:06d}{self.image_ext}")
            if self.image_source_dir is not None
            else self.root / "images" / f"{i:06d}{self.image_ext}"
        )
        if self.use_numbered_images and img_path.exists():
            return np.asarray(Image.open(img_path).convert("RGB"))
        with self._lock:
            if self._cap is None:
                self._cap = cv2.VideoCapture(str(self.video))
                self._cap_next = 0
            if (
                i != self._cap_next
            ):  # only seek when the stream is not already positioned
                if (
                    0 < i - self._cap_next <= 8
                ):  # short forward hop: grab frames instead of a keyframe seek
                    for _ in range(i - self._cap_next):
                        self._cap.grab()
                else:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, bgr = self._cap.read()
            if not ok:
                raise IOError(f"frame {i}")
            self._cap_next = i + 1
        return bgr[..., ::-1].copy()

    def close(self):
        self._pool.shutdown(wait=True)
        if self._cap is not None:
            self._cap.release()

    def crop(self, center, yaw, half_w, half_h, out_w):
        """North-agnostic DOP crop: similarity map crop pixel (u, v) -> world XY.

        The crop's +u axis points along world heading ``yaw`` (rad), +v to its right.
        Returns (image, A) with XY = A @ (u, v, 1).
        """
        out_h = int(round(out_w * half_h / half_w))
        s = 2 * half_w / out_w  # metres per crop pixel
        c, sn = np.cos(yaw), np.sin(yaw)
        ex = np.array([c, sn])
        ey = np.array([sn, -c])  # right-handed image axes
        o = np.asarray(center) - half_w * ex - half_h * ey
        A = np.column_stack([s * ex, s * ey, o])  # 2x3
        # world XY -> DOP pixel (col, row)
        to_px = np.array(
            [
                [1 / self.gsd, 0, -self.left / self.gsd - 0.5],
                [0, -1 / self.gsd, self.top / self.gsd - 0.5],
            ]
        )
        M = to_px @ np.vstack([A, [0, 0, 1]])  # crop px -> DOP px
        img = cv2.warpAffine(
            self.dop,
            M,
            (out_w, out_h),
            flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
        )
        return img, A
