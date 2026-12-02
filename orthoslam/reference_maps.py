"""Deterministic reference-map interventions, never applied to scoring data.

Noise and block offsets are fixed in world coordinates for the whole flight.
"""

from dataclasses import dataclass

import numpy as np


class GridSurface:
    def __init__(self, height, bounds, gsd):
        self.h = np.asarray(height, dtype=np.float32)
        self.left, self.bottom, self.right, self.top = [float(b) for b in bounds]
        self.gsd = float(gsd)

    def __call__(self, X, Y):
        col = (X - self.left) / self.gsd - 0.5
        row = (self.top - Y) / self.gsd - 0.5
        H, W = self.h.shape
        ok = (col >= 0) & (row >= 0) & (col < W - 1) & (row < H - 1)
        c0 = np.clip(np.floor(col).astype(int), 0, W - 2)
        r0 = np.clip(np.floor(row).astype(int), 0, H - 2)
        fc, fr = col - c0, row - r0
        h = self.h
        z = (1 - fr) * ((1 - fc) * h[r0, c0] + fc * h[r0, c0 + 1]) + fr * (
            (1 - fc) * h[r0 + 1, c0] + fc * h[r0 + 1, c0 + 1]
        )
        z = np.where(ok, z, np.nan)
        return z


@dataclass(frozen=True)
class MapCondition:
    mode: str = "clean"
    level: float = 0.0
    seed: int = 0
    block_m: float = 50.0
    correlation_m: float = 20.0

    def __post_init__(self):
        if self.mode not in ("clean", "shift", "noise", "patch"):
            raise ValueError("Unknown map intervention")
        if not np.isfinite(self.level) or self.block_m <= 0 or self.correlation_m <= 0:
            raise ValueError("Invalid map intervention parameters")
        if self.mode != "patch" and self.level < 0:
            raise ValueError("Negative intervention severity")
        if self.mode == "clean" and self.level != 0:
            raise ValueError("Clean condition must have zero severity")


def block_uniform(X, Y, size, seed):
    """Stable pseudo-random U[0,1) per geographic block, including negative XY."""
    a = np.floor(np.asarray(X) / size).astype(np.int64).astype(np.uint64)
    b = np.floor(np.asarray(Y) / size).astype(np.int64).astype(np.uint64)
    with np.errstate(over="ignore"):
        v = a * np.uint64(0x9E3779B97F4A7C15) ^ b * np.uint64(0xBF58476D1CE4E5B9)
        v ^= np.uint64(seed % (2**64))
        v = (v ^ (v >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        v = (v ^ (v >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        v ^= v >> np.uint64(31)
    return (v >> np.uint64(11)).astype(float) / 2**53


class ReferenceSurface:
    def __init__(self, surface, condition):
        self.condition = condition
        self.surface = surface
        rng = np.random.default_rng(condition.seed)
        self.waves = rng.normal(size=(16, 2)) / condition.correlation_m
        self.phase = rng.uniform(0, 2 * np.pi, 16)

    def __call__(self, X, Y):
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))
        c = self.condition
        # A diagonal offset with norm `level`, held fixed throughout a flight.
        shift = c.level / np.sqrt(2) if c.mode == "shift" else 0.0
        z = self.surface(X - shift, Y - shift)
        if c.mode == "noise":
            xy = np.column_stack([X.ravel(), Y.ravel()])
            field = np.sin(xy @ self.waves.T + self.phase).sum(axis=1) / np.sqrt(8.0)
            z = z + c.level * field.reshape(X.shape)
        if c.mode == "patch":
            z = z + c.level * (block_uniform(X, Y, c.block_m, c.seed) < 0.25)
        return z


def select_dop(meta, kind="true", year=None):
    entries = sorted(meta.get("dops", {}).values(), key=lambda e: e.get("year", 0))
    if year is not None:
        entries = [e for e in entries if e.get("year") == year]
        if not entries:
            raise ValueError(f"Requested DOP year {year} is unavailable")
    if kind not in ("true", "standard", "any"):
        raise ValueError("DOP kind must be true, standard or any")
    subset = [e for e in entries if e.get("is_truedop") == (kind == "true")]
    # Preserve historical latest-year fallback only for default selection.
    if kind != "any" and subset:
        entries = subset
    elif kind != "any" and year is not None:
        raise ValueError(f"DOP year {year} is not of requested kind {kind}")
    if not entries:
        raise ValueError("No orthophoto metadata")
    return entries[-1]
