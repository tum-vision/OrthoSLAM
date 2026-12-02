"""Index DINOv2 patch features with VLAD, PCA whitening, and FAISS."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
import torch.nn.functional as F

from .config import PATCH

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ValueExtractor:
    """Extract value vectors from the selected DINOv2 attention block."""

    def __init__(self, arch="dinov2_vitl14", layer=18, device=None):
        self.device = device or pick_device()
        model = torch.hub.load("facebookresearch/dinov2:main", arch, trust_repo=True)
        if getattr(model, "chunked_blocks", False):
            raise ValueError(f"{arch}: chunked blocks, blocks[layer] is not one block")
        if not 0 <= layer < len(model.blocks):
            raise ValueError(f"{arch} has {len(model.blocks)} blocks, no block {layer}")
        model.blocks = torch.nn.ModuleList(list(model.blocks)[: layer + 1])
        self.model = model.eval().to(self.device)
        self.n_prefix = 1 + getattr(
            model, "num_register_tokens", 0
        )  # CLS, then registers, then patches
        self.dim = model.embed_dim
        self.patch = model.patch_size
        self._value = None
        self.model.blocks[layer].attn.qkv.register_forward_hook(self._hook)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def _hook(self, _module, _inp, out):  # out: [B, N, 3 * D], ordered q, k, v
        B, N, _ = out.shape
        self._value = out.reshape(B, N, 3, -1)[:, :, 2]

    @torch.no_grad()
    def __call__(self, images):
        """uint8 RGB [B, H, W, 3] -> L2-normalised patch descriptors [B, N_patches, D]."""
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            self.model.forward_features(x)
        return F.normalize(self._value[:, self.n_prefix :].float(), dim=-1)


def circle_mask(side, patch=PATCH):
    """Patches whose centre lies inside the inscribed circle."""
    n = side // patch
    c = (np.arange(n) + 0.5) * patch - side / 2
    yy, xx = np.meshgrid(c, c, indexing="ij")
    return torch.from_numpy((xx**2 + yy**2 <= (side / 2) ** 2).ravel())


class VLAD:
    """Hard-assignment VLAD: residual sum per centre, intra-normalisation, global L2."""

    def __init__(self, centers):
        self.centers = F.normalize(
            torch.as_tensor(np.asarray(centers), dtype=torch.float32), dim=-1
        )

    def __call__(self, d):
        """[B, N, D] -> [B, K * D]."""
        C = self.centers.to(d.device)
        a = (d @ C.T).argmax(-1)
        V = torch.zeros(
            d.shape[0], C.shape[0], d.shape[-1], device=d.device, dtype=d.dtype
        )
        V.scatter_add_(1, a[..., None].expand_as(d), d - C[a])
        return F.normalize(F.normalize(V, dim=-1).flatten(1), dim=-1)


def fit_vocabulary(extractor, batches, cfg, n_images):
    """Fit spherical k-means centers to a sample of target-map patch descriptors."""
    rng = np.random.default_rng(cfg.seed)
    mask = circle_mask(cfg.input_side, extractor.patch)
    x, pos = None, 0
    for batch in batches:
        descriptors = extractor(batch)
        descriptors = descriptors[:, mask.to(descriptors.device)].cpu().numpy()
        for row in descriptors:
            n = min(cfg.vocab_desc_per_tile, len(row))
            if x is None:
                x = np.empty((n_images * n, row.shape[1]), np.float32)
            x[pos : pos + n] = row[rng.choice(len(row), n, replace=False)]
            pos += n
    x = x[:pos]
    km = faiss.Kmeans(
        x.shape[1],
        cfg.k,
        niter=cfg.vocab_iters,
        seed=cfg.seed,
        spherical=True,
        max_points_per_centroid=len(x) // cfg.k + 1,
    )  # the default would silently keep 256 per centre
    km.train(x)
    return km.centroids.copy()


def tile_grid(dop_wh, sides_px, stride):
    """(x, y, side) tiles at every side, with the last row and column flush to the edge so nothing stays uncovered."""
    W, H = dop_wh
    tiles = []
    for s in sorted({min(int(round(s)), W, H) for s in sides_px}):
        step = max(1, int(s * stride))
        xs = sorted({*range(0, W - s + 1, step), W - s})
        ys = sorted({*range(0, H - s + 1, step), H - s})
        tiles += [(x, y, s) for y in ys for x in xs]
    return np.array(tiles, dtype=np.int32)


def drop_nodata(dop, tiles, max_black):
    """Tiles with at most max_black no-data pixels, judged on a coarse grid."""
    black = (dop[::8, ::8].sum(-1) == 0).astype(np.float64)
    integral = cv2.integral(black)
    x0, y0 = tiles[:, 0] // 8, tiles[:, 1] // 8
    x1 = np.minimum((tiles[:, 0] + tiles[:, 2]) // 8, black.shape[1])
    y1 = np.minimum((tiles[:, 1] + tiles[:, 2]) // 8, black.shape[0])
    share = (
        integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    ) / np.maximum((x1 - x0) * (y1 - y0), 1)
    return tiles[share <= max_black]


def tile_batches(dop, tiles, side, batch_size):
    for i in range(0, len(tiles), batch_size):
        yield np.stack(
            [
                cv2.resize(
                    dop[y : y + s, x : x + s],
                    (side, side),
                    interpolation=cv2.INTER_AREA,
                )
                for x, y, s in tiles[i : i + batch_size]
            ]
        )


def fit_whitening(x, dim, seed=0, max_fit=5000):
    """Solve PCA whitening in the sample Gram matrix."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) > max_fit:
        rng = np.random.default_rng(seed)
        x = x[rng.choice(len(x), max_fit, replace=False)]
    mean = x.mean(0)
    X = torch.from_numpy(x - mean)
    w, U = torch.linalg.eigh((X @ X.T).double())  # ascending
    dim = min(dim, x.shape[1], len(x) - 1)  # centred rank: n - 1
    w, U = w[-dim:].flip(0), U[:, -dim:].flip(1)
    P = (X.T @ U.float()) / w.float().clamp_min(1e-12)[
        None
    ]  # V S^-1, up to one overall scale
    return mean, P.numpy()


@dataclass
class DopDatabase:
    tiles: np.ndarray  # (N, 3) x, y, side in DOP pixels
    index: faiss.Index
    mean: np.ndarray  # whitening
    P: np.ndarray
    centers: np.ndarray  # VLAD vocabulary
    info: dict

    def project(self, x):
        y = np.ascontiguousarray(
            (np.asarray(x, dtype=np.float32) - self.mean) @ self.P, dtype=np.float32
        )
        faiss.normalize_L2(y)
        return y

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "tiles.npy", self.tiles)
        faiss.write_index(self.index, str(path / "index.faiss"))
        np.savez(path / "whitening.npz", mean=self.mean, P=self.P)
        np.save(path / "centers.npy", self.centers)
        (path / "info.json").write_text(json.dumps(self.info, indent=1))

    @classmethod
    def load(cls, path):
        path = Path(path)
        centers = np.load(path / "centers.npy")
        white = np.load(path / "whitening.npz")
        return cls(
            np.load(path / "tiles.npy"),
            faiss.read_index(str(path / "index.faiss")),
            white["mean"],
            white["P"],
            centers,
            json.loads((path / "info.json").read_text()),
        )


def encode(extractor, pool, batch, mask):
    d = extractor(batch)
    return pool(d[:, mask.to(d.device)]).cpu().numpy()


def build_database(dop, gsd, sides_m, extractor, cfg, log=print):
    """Index square tiles of the orthophoto with a vocabulary fitted to that map."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    grid = tile_grid(dop.shape[1::-1], np.asarray(sides_m) / gsd, cfg.stride)
    tiles = drop_nodata(dop, grid, cfg.max_black)
    if len(tiles) < 4:
        raise ValueError(f"only {len(tiles)} tiles with data")
    log(f"{len(tiles)} tiles, sides {sorted(set(tiles[:, 2].tolist()))} px")
    side, bs = cfg.input_side, cfg.batch_size
    rng = np.random.default_rng(cfg.seed)
    sample = tiles[
        rng.choice(len(tiles), min(cfg.vocab_tiles, len(tiles)), replace=False)
    ]
    centers = fit_vocabulary(
        extractor, tile_batches(dop, sample, side, bs), cfg, len(sample)
    )
    t_vocab = time.perf_counter() - t0
    pool = VLAD(centers)
    mask = circle_mask(side, extractor.patch)
    raw, pos = (
        None,
        0,
    )  # one array: a list and its concatenation would need twice the RAM
    for i, batch in enumerate(tile_batches(dop, tiles, side, bs)):
        v = encode(extractor, pool, batch, mask)
        if raw is None:
            raw = np.empty((len(tiles), v.shape[1]), np.float32)
        raw[pos : pos + len(v)] = v
        pos += len(v)
        if i % 50 == 0:
            log(
                f"  encoded {min((i + 1) * bs, len(tiles))}/{len(tiles)}, {time.perf_counter() - t0:.0f} s"
            )
    t_encode = time.perf_counter() - t0
    mean, P = fit_whitening(raw, cfg.pca_dim, cfg.seed)
    db = DopDatabase(tiles, faiss.IndexFlatIP(P.shape[1]), mean, P, centers, {})
    db.index.add(db.project(raw))
    log(
        f"  encoded in {t_encode:.0f} s, whitening done at {time.perf_counter() - t0:.0f} s"
    )
    db.info = dict(
        n_tiles=len(tiles),
        pca_dim=P.shape[1],
        raw_dim=int(raw.shape[1]),
        gsd=float(gsd),
        sides_m=[float(s) for s in sides_m],
        vocab_s=t_vocab,
        build_s=time.perf_counter() - t0,
        peak_gpu_gb=torch.cuda.max_memory_allocated() / 2**30
        if torch.cuda.is_available()
        else 0.0,
    )
    return db


def query_views(frame, cfg):
    """Rotate the frame's central square by each query angle."""
    h, w = frame.shape[:2]
    m = min(w, h)
    square = frame[(h - m) // 2 : (h - m) // 2 + m, (w - m) // 2 : (w - m) // 2 + m]
    s = cfg.input_side
    square = cv2.resize(square, (s, s), interpolation=cv2.INTER_AREA)
    angles = 360.0 * np.arange(cfg.rotations) / cfg.rotations
    c = (s - 1) / 2
    views = [
        cv2.warpAffine(
            square,
            cv2.getRotationMatrix2D((c, c), float(a), 1.0),
            (s, s),
            flags=cv2.INTER_LINEAR,
        )
        for a in angles
    ]
    return np.stack(views), angles


@dataclass
class Candidate:
    tile: tuple  # x, y, side in DOP pixels
    score: float
    rotation_deg: float  # counter-clockwise rotation of the frame towards the DOP


def per_size_order(ranked):
    """Rounds over the tile sizes, by score within a round. ranked: ((x, y, side), value) by falling score."""
    seen, rounds = {}, []
    for (_, _, side), _ in ranked:
        rounds.append(seen.get(side, 0))
        seen[side] = rounds[-1] + 1
    return [ranked[i] for i in np.argsort(rounds, kind="stable")]


def retrieve(frame, db, extractor, cfg):
    """Online: ranked candidates of the frame, best score per tile over the query rotations."""
    views, angles = query_views(frame, cfg)
    pool = VLAD(db.centers)
    mask = circle_mask(cfg.input_side, extractor.patch)
    q = np.concatenate(
        [
            encode(extractor, pool, views[i : i + cfg.batch_size], mask)
            for i in range(0, len(views), cfg.batch_size)
        ]
    )
    D, I = db.index.search(db.project(q), len(db.tiles))
    best = {}
    for r, (scores, ids) in enumerate(zip(D, I)):
        for s, i in zip(scores, ids):
            if i < 0:
                continue
            place = tuple(int(v) for v in db.tiles[i])
            if s > best.get(place, (-np.inf, 0.0))[0]:
                best[place] = float(s), float(angles[r])
    ranked = sorted(best.items(), key=lambda kv: -kv[1][0])
    ranked = per_size_order(ranked)[: cfg.retrieve_k]
    return [Candidate(place, s, rotation) for place, (s, rotation) in ranked]
