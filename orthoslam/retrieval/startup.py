"""Build the DOP index and estimate the first orthographic–perspective pose."""

import gc
import hashlib

import cv2
import numpy as np

from orthoslam.matching import RomaTurbo
from .config import DopInitConfig
from .initialize import DopLocalizer, DopRaster


def make_localizer(images, K, size, agl_range, index):
    scale_range = [int(v) if int(v) == v else v for v in agl_range]
    cfg = DopInitConfig(agl_range_m=scale_range)
    raster = DopRaster(images.dop, images.gsd, images.left, images.top)
    camera = hashlib.sha256(K.tobytes() + str(size).encode()).hexdigest()[:16]
    localizer = DopLocalizer(raster, K, size, cfg, cache_dir=index / camera)
    return localizer


def estimate_first_pose(localizer, images, K, size, rgb):
    import torch

    cv2.setRNGSeed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    candidates = localizer.retrieve(rgb)
    localizer.extractor = None
    gc.collect()
    torch.cuda.empty_cache()
    localizer.matcher = RomaTurbo("turbo")
    found = localizer.verify(rgb, candidates)
    if not found.success:
        raise RuntimeError("No DOP retrieval candidate passed geometric verification")
    from .pose import DopMatcher

    crop = images.crop(*found.oriented_crop(localizer.dop, size), 640)
    matches, attitude, xy = DopMatcher(images, localizer.matcher, K, size).first_pose(
        rgb,
        None,
        None,
        None,
        10.0,
        roma_setting="fast",
        n=2000,
        keep=0.25,
        min_share=0.05,
        refine="weighted",
        crop=crop,
    )
    if attitude is None:
        raise RuntimeError("The retrieved map crop did not yield a first camera pose")
    cache = dict(x=matches.x, XY=matches.XY, R=attitude, C=np.r_[xy, 0.0])
    localizer.matcher = None
    torch.cuda.empty_cache()
    return cache
