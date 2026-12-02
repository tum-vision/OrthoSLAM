"""Configuration of the prior-free first-frame DOP localization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

PATCH = 14


@dataclass
class DopInitConfig:
    # backbone: DINOv2 value facet of blocks[layer] (AnyLoc: ViT-g/14 block 31 of 40)
    backbone: str = "dinov2_vitl14"
    layer: int = 18
    input_side: int = 448  # network input of tiles and queries, multiple of 14
    batch_size: int = 16
    # tiles: side = AGL x (short image side / fx), a geometric series over the assumed AGL range
    agl_range_m: tuple = (100.0, 800.0)
    scale_ratio: float = 1.5
    stride: float = 0.5  # fraction of the tile side
    max_black: float = 0.3  # tiles with more no-data pixels are dropped

    # pooling and index
    k: int = 32
    pca_dim: int = 512
    vocab_tiles: int = 300
    vocab_desc_per_tile: int = 300
    vocab_iters: int = 50

    # online retrieval
    rotations: int = 12
    retrieve_k: int = 50  # ranked list length, recall@k and the verification pool

    # verification
    verify_k: int = 5  # candidates verified, after NMS over retrieve_k
    nms_iou: float = 0.3
    verify_enlarge: float = (
        2.0  # the frame's long side and the rotation need more than the tile side
    )
    verify_crop_px: int = 640  # longer side of the DOP crop given to the matcher
    frame_px: int = 1024  # longer side of the frame given to the matcher
    n_matches: int = 2000  # RoMa v2 sampling needs O((4n)^2) memory for its KDE: 5000 takes about 1.5 GB more
    min_certainty: float = (
        0.5  # matcher certainty a match needs to enter the homography
    )
    ransac_px: float = 3.0  # MAGSAC threshold in crop-sized pixels
    ransac_iters: int = 5000
    min_inliers: int = 100  # minimum homography support
    min_inlier_ratio: float = 0.1  # minimum homography inlier ratio
    crop_margin: float = 0.15  # of the footprint size, around the output crop
    seed: int = 0

    def __post_init__(self):
        if self.input_side % PATCH:
            raise ValueError(f"input_side must be a multiple of {PATCH}")

    def db_key(self, dop_id):
        """Keep the cache key for the published square-tile VLAD index."""
        return _sha(
            [
                dop_id,
                "",
                self.backbone,
                self.layer,
                self.input_side,
                True,
                self.agl_range_m,
                self.scale_ratio,
                None,
                self.stride,
                self.max_black,
                "vlad",
                self.k,
                self.pca_dim,
                self.vocab_tiles,
                self.vocab_desc_per_tile,
                self.vocab_iters,
                "target",
                3.0,
                self.seed,
            ]
        )


def _sha(items):
    return hashlib.sha1(json.dumps(items, default=list).encode()).hexdigest()[:16]


def tile_sides_m(cfg, K, wh):
    """Tile sides in meters: the ground extent of the query's central square, at near-nadir, over the AGL range."""
    lo, hi = cfg.agl_range_m
    n = int(np.ceil(np.log(hi / lo) / np.log(cfg.scale_ratio))) + 1
    return lo * cfg.scale_ratio ** np.arange(n) * min(wh) / K[0, 0]
