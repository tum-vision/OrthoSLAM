"""End-to-end API: (DOP, first frame) -> crop of the DOP that the frame sees. No pose prior, DSM, GPS or IMU.

Offline: DopLocalizer.build (per DOP, cached). Online: DopLocalizer.__call__ (once per sequence).
"""

from __future__ import annotations

import gc
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .config import DopInitConfig, tile_sides_m
from .index import DopDatabase, ValueExtractor, build_database, retrieve
from ..matching import RomaTurbo
from .verify import apply_h, verify_candidates

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "results" / "dop_init_cache"


@dataclass
class DopRaster:
    """RGB orthophoto and its georeference (SceneImages convention: X = left + (col + 0.5) gsd)."""

    image: np.ndarray
    gsd: float
    left: float = 0.0
    top: float = 0.0

    def to_world(self, px):
        px = np.asarray(px, float)
        return np.c_[
            self.left + (px[:, 0] + 0.5) * self.gsd,
            self.top - (px[:, 1] + 0.5) * self.gsd,
        ]

    def content_id(self):
        h = hashlib.sha1(self.image[::64, ::64].tobytes())
        h.update(repr((self.image.shape, self.gsd, self.left, self.top)).encode())
        return h.hexdigest()[:16]


@dataclass
class DopInitResult:
    success: bool
    H_frame_to_dop: np.ndarray | None
    score: float

    def oriented_crop(self, dop, wh, margin=1.3, pad_m=10.0):
        """(center XY, yaw, half_w, half_h) of a heading-aligned crop for SceneImages.crop, as matching.crop_from_estimate."""
        w, h = wh
        grid = np.array(
            [[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2], [w, h / 2]], float
        )
        P = dop.to_world(apply_h(self.H_frame_to_dop, grid))
        fwd = P[5] - P[4]
        yaw = float(np.arctan2(fwd[1], fwd[0]))
        c, s = np.cos(yaw), np.sin(yaw)
        ctr = P[:4].mean(0)
        loc = (P[:4] - ctr) @ np.array([[c, s], [s, -c]]).T
        return (
            ctr,
            yaw,
            margin * np.abs(loc[:, 0]).max() + pad_m,
            margin * np.abs(loc[:, 1]).max() + pad_m,
        )


class DopLocalizer:
    def __init__(
        self,
        dop: DopRaster,
        K,
        wh,
        cfg=None,
        cache_dir=DEFAULT_CACHE,
        extractor=None,
        matcher=None,
        log=print,
    ):
        self.dop, self.K, self.wh = dop, np.asarray(K, float), tuple(wh)
        self.cfg, self.cache_dir, self.log = (
            cfg or DopInitConfig(),
            Path(cache_dir),
            log,
        )
        self.extractor, self.matcher = extractor, matcher
        self.owns_extractor = extractor is None
        self.db = None

    def _extractor(self):
        if self.extractor is None:
            self.extractor = ValueExtractor(self.cfg.backbone, self.cfg.layer)
        return self.extractor

    def _matcher(self):
        if self.matcher is None:
            self.matcher = RomaTurbo()
        return self.matcher

    def build(self):
        """Load the database of this DOP and config, or build and cache it."""
        path = (
            self.cache_dir
            / f"{self.dop.content_id()}_{self.cfg.db_key(self.dop.content_id())}"
        )
        if (path / "info.json").exists():
            self.db = DopDatabase.load(path)
            self.log(f"database loaded: {path.name}, {len(self.db.tiles)} tiles")
            return self.db
        sides = tile_sides_m(self.cfg, self.K, self.wh)
        self.db = build_database(
            self.dop.image, self.dop.gsd, sides, self._extractor(), self.cfg, self.log
        )
        self.db.save(path)
        self.log(
            f"database built in {self.db.info['build_s']:.0f} s, {self.db.info['peak_gpu_gb']:.1f} GB peak GPU: {path.name}"
        )
        return self.db

    def retrieve(self, frame):
        return retrieve(frame, self.db, self._extractor(), self.cfg)

    def verify(self, frame, candidates) -> DopInitResult:
        verified = verify_candidates(
            frame, self.dop.image, candidates, self._matcher(), self.cfg
        )
        return self._result(frame, verified)

    def __call__(self, frame) -> DopInitResult:
        if self.db is None:
            raise RuntimeError("build() the database first")
        torch.manual_seed(self.cfg.seed)
        candidates = self.retrieve(frame)
        if self.owns_extractor:  # runs once per sequence: the backbone must not share the GPU with the matcher
            self.extractor = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return self.verify(frame, candidates)

    def _result(self, frame, verified):
        best = verified[0] if verified else None
        if best is None or best.H is None:
            return DopInitResult(False, None, 0.0)
        h, w = frame.shape[:2]
        cfg, W, H = self.cfg, self.dop.image.shape[1], self.dop.image.shape[0]
        q = apply_h(best.H, np.array([[0, 0], [w, 0], [w, h], [0, h]], float))
        lo, hi = q.min(0), q.max(0)
        pad = cfg.crop_margin * (hi - lo)
        x0, y0 = np.floor(np.maximum(lo - pad, 0)).astype(int)
        x1, y1 = np.ceil(np.minimum(hi + pad, [W, H])).astype(int)
        inside = x1 > x0 and y1 > y0
        ok = (
            inside
            and best.inliers >= cfg.min_inliers
            and best.inlier_ratio >= cfg.min_inlier_ratio
        )
        return DopInitResult(bool(ok), best.H, float(best.inliers))
