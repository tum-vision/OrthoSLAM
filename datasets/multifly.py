"""MultiFly (Fraunhofer, RGB + OxTS INS) flights and the Bavarian DOP20 / DOM20 map tiles.

Frames:
- world: the INS ``pos_*`` frame. Local ENU (true north) at ``ins/nav_sat_ref.json``, ellipsoidal heights. The README
  calls it "UTM zone 32N axes", but it is rotated by the UTM grid convergence (1.7-1.8 deg) against UTM.
- map: ETRS89 / UTM 32N (EPSG:25832) + DHHN2016 heights, the frame of the DOP/DSM tiles (1 km, 20 cm,
  named ``32{E_km}_{N_km}``, lower-left corner).
- world_utm: UTM 32N of the GNSS (E, N) + ellipsoidal height, i.e. the map frame before the datum/geoid offset.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

Image.MAX_IMAGE_PIXELS = None

FLIGHTS = [f"scene_{s}_{h}m" for s in (1, 2, 3, 4) for h in (30, 50)]
GSD = 0.2
A_GRS80, F_GRS80 = 6378137.0, 1 / 298.257222101


# ----------------------------------------------------------------------------- geodesy
def latlon_to_utm32(lat, lon):
    """Geodetic (deg, GRS80/WGS84) -> UTM 32N (E, N); Krueger series, mm accuracy. Vectorized."""
    a, f = A_GRS80, F_GRS80
    k0, lon0, fe = 0.9996, math.radians(9.0), 500000.0
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    al = [
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16,
        13 * n**2 / 48 - 3 * n**3 / 5,
        61 * n**3 / 240,
    ]
    e = math.sqrt(f * (2 - f))
    phi, lam = np.radians(lat), np.radians(lon) - lon0
    t = np.sinh(np.arctanh(np.sin(phi)) - e * np.arctanh(e * np.sin(phi)))
    xi = np.arctan2(t, np.cos(lam))
    eta = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    x = xi + sum(
        al[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta) for j in range(3)
    )
    y = eta + sum(
        al[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta) for j in range(3)
    )
    return fe + k0 * A * y, k0 * A * x


def geodetic_to_ecef(lat, lon, h):
    e2 = F_GRS80 * (2 - F_GRS80)
    phi, lam = np.radians(lat), np.radians(lon)
    N = A_GRS80 / np.sqrt(1 - e2 * np.sin(phi) ** 2)
    return np.stack(
        [
            (N + h) * np.cos(phi) * np.cos(lam),
            (N + h) * np.cos(phi) * np.sin(lam),
            (N * (1 - e2) + h) * np.sin(phi),
        ],
        -1,
    )


def ecef_to_geodetic(X):
    e2 = F_GRS80 * (2 - F_GRS80)
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    phi = np.arctan2(z, p * (1 - e2))
    for _ in range(6):
        N = A_GRS80 / np.sqrt(1 - e2 * np.sin(phi) ** 2)
        h = p / np.cos(phi) - N
        phi = np.arctan2(z, p * (1 - e2 * N / (N + h)))
    return np.degrees(phi), np.degrees(lon), h


def enu_rotation(lat, lon):
    """ENU -> ECEF rotation at (lat, lon)."""
    p, l = np.radians(lat), np.radians(lon)
    return np.array(
        [
            [-np.sin(l), -np.sin(p) * np.cos(l), np.cos(p) * np.cos(l)],
            [np.cos(l), -np.sin(p) * np.sin(l), np.cos(p) * np.sin(l)],
            [0.0, np.cos(p), np.sin(p)],
        ]
    )


def world_to_utm(ref, P):
    """World (local ENU at ref, meters) -> (E, N, ellipsoidal h). Exact, vectorised over P (..., 3)."""
    X = (
        geodetic_to_ecef(ref["latitude"], ref["longitude"], ref["altitude"])
        + np.asarray(P) @ enu_rotation(ref["latitude"], ref["longitude"]).T
    )
    lat, lon, h = ecef_to_geodetic(X)
    E, N = latlon_to_utm32(lat, lon)
    return np.stack([E, N, h], -1)


def world_to_utm_similarity(ref, P):
    """Least-squares similarity p_utm = s R p_world + t over the points P (exact to < 1 cm over a few 100 m)."""
    Q = world_to_utm(ref, P)
    mp, mq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = (U @ D @ Vt).T
    s = float(np.trace(np.diag(S) @ D) / ((P - mp) ** 2).sum())
    t = mq - s * R @ mp
    res = np.linalg.norm(Q - (s * P @ R.T + t), axis=1).max()
    return s, R, t, float(res)


# ----------------------------------------------------------------------------- flight data
def _read_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for k in rows[0]:
        try:
            out[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
        except ValueError:
            pass
    return out


class Flight:
    def __init__(self, name, root):
        self.name = name
        self.dir = Path(root) / name
        cal = json.loads((Path(root) / "calibration.json").read_text())
        c = cal["camera"]
        self.K = np.array(c["K"], float)
        self.dist = np.array(c["distortion"], float)
        self.wh = (int(c["image_width"]), int(c["image_height"]))
        self.T_ic = np.array(cal["T_imu_cam"]["matrix"], float)  # p_imu = T p_cam
        self.ref = json.loads((self.dir / "ins" / "nav_sat_ref.json").read_text())
        self.ins = _read_csv(self.dir / "ins" / "ins.csv")
        self.ins_t = self.ins["timestamp_ns"].astype(np.int64)
        self.img_t = np.loadtxt(
            self.dir / "cam_4" / "timestamp" / "timestamp.csv", dtype=np.int64
        )
        self.P = np.c_[self.ins["pos_x"], self.ins["pos_y"], self.ins["pos_z"]]
        q = np.c_[self.ins["qx"], self.ins["qy"], self.ins["qz"], self.ins["qw"]]
        self._t0 = self.ins_t[0]
        ok = np.isfinite(self.P).all(1) & np.isfinite(q).all(
            1
        )  # a few rows lack pos/attitude (e.g. 15486)
        self._pt, self._P = self.ins_t[ok], self.P[ok]
        self._slerp = Slerp((self._pt - self._t0) * 1e-9, Rotation.from_quat(q[ok]))
        self.valid = np.isfinite(self.ins["pos_std_x"])  # INS initialized

    def __len__(self):
        return len(self.img_t)

    def image(self, i, undistort=True):
        img = np.asarray(
            Image.open(self.dir / "cam_4" / "image_raw" / f"{i:06d}.png").convert("RGB")
        )
        return cv2.undistort(img, self.K, self.dist) if undistort else img

    def imu_pose(self, t_ns):
        """(R_wb, p_wb) at t (ns), linear position / slerp attitude."""
        t_ns = np.clip(np.asarray(t_ns, np.int64), self._pt[0], self._pt[-1])
        s = (t_ns - self._t0) * 1e-9
        p = np.stack([np.interp(t_ns, self._pt, self._P[:, k]) for k in range(3)], -1)
        return self._slerp(s).as_matrix(), p

    def camera_pose(self, t_ns, dt=0.0):
        """Camera -> world (R_wc, C_w) at t + dt (s)."""
        R_wb, p = self.imu_pose(np.asarray(t_ns, np.int64) + np.int64(round(dt * 1e9)))
        return R_wb @ self.T_ic[:3, :3], p + R_wb @ self.T_ic[:3, 3]

    def velocity(self, t_ns, h=0.1):
        dn = np.int64(h * 1e9)
        return (self.imu_pose(t_ns + dn)[1] - self.imu_pose(t_ns - dn)[1]) / (2 * h)

    def ins_valid_at(self, t_ns):
        return self.valid[
            np.clip(np.searchsorted(self.ins_t, t_ns), 0, len(self.valid) - 1)
        ]


# ----------------------------------------------------------------------------- map tiles
class MapTiles:
    """DOP + DSM mosaic of the 1 km tiles over an (E, N) box. Same interface as matching.SceneImages for crops."""

    def __init__(self, e0, n0, e1, n1, root):
        root = Path(root)
        self.left, self.bottom = (
            math.floor(e0 / 1000) * 1000.0,
            math.floor(n0 / 1000) * 1000.0,
        )
        self.right, self.top = (
            math.ceil(e1 / 1000) * 1000.0,
            math.ceil(n1 / 1000) * 1000.0,
        )
        self.gsd = GSD
        W, H = (
            int(round((self.right - self.left) / GSD)),
            int(round((self.top - self.bottom) / GSD)),
        )
        self.dop = np.zeros((H, W, 3), np.uint8)
        self.dsm = np.full((H, W), np.nan, np.float32)
        self.tiles = []
        for te in range(int(self.left) // 1000, int(self.right) // 1000):
            for tn in range(int(self.bottom) // 1000, int(self.top) // 1000):
                c0, r0 = (
                    int(round((te * 1000 - self.left) / GSD)),
                    int(round((self.top - (tn + 1) * 1000) / GSD)),
                )
                name = f"32{te}_{tn}"
                paths = (
                    ("dop", root / "dop" / f"{name}.tif"),
                    ("dsm", root / "dsm" / f"{name}_20_DOM.tif"),
                )
                if not all(p.exists() for _, p in paths):
                    print(f"MapTiles: {name} missing, left empty")
                    continue
                for kind, path in paths:
                    im = Image.open(path)
                    tp = im.tag_v2.get(33922)
                    assert (tp[3], tp[4]) == (te * 1000, (tn + 1) * 1000), (path, tp)
                    a = np.asarray(im.convert("RGB") if kind == "dop" else im)
                    if kind == "dop":
                        self.dop[r0 : r0 + a.shape[0], c0 : c0 + a.shape[1]] = a
                    else:
                        a = a.astype(np.float32)
                        a[a <= -9998] = np.nan
                        self.dsm[r0 : r0 + a.shape[0], c0 : c0 + a.shape[1]] = a
                self.tiles.append(name)

    def to_px(self, E, N):
        return (np.asarray(E) - self.left) / GSD - 0.5, (
            self.top - np.asarray(N)
        ) / GSD - 0.5


# Map and pose preparation
MARGIN_M = 400.0
CALIB = Path(__file__).resolve().parents[1] / "configs" / "multifly_alignment.json"


def scene_map(scene, root, calibration):
    """The flight in a local map frame: x = E - E0, y = N - N0, z = DHHN2016 height (m), with (E0, N0) the UTM 32N
    position of nav_sat_ref rounded to 1 m. GT camera poses come from the INS through T_map_world
    (configs/multifly_alignment.json). Returns a dict with the flight, origin, DOP/DSM rasters
    (cropped to the flight +- MARGIN_M), and per-image GT poses Rs (camera -> map) and Cs."""
    fl = Flight(scene, root)
    cal = json.loads(calibration.read_text())["flights"][scene]
    T = np.array(cal["T_map_world"])
    s = np.linalg.norm(T[:3, 0])
    R_mw = T[:3, :3] / s
    E0, N0 = (
        round(v) for v in latlon_to_utm32(fl.ref["latitude"], fl.ref["longitude"])
    )
    R_wc, C_w = fl.camera_pose(fl.img_t)
    Cs = C_w @ T[:3, :3].T + T[:3, 3] - [E0, N0, 0.0]
    Rs = R_mw @ R_wc
    Pv = fl.P[fl.valid] @ T[:3, :3].T + T[:3, 3]
    lo, hi = Pv[:, :2].min(0) - MARGIN_M, Pv[:, :2].max(0) + MARGIN_M
    tiles = MapTiles(lo[0], lo[1], hi[0], hi[1], root)
    c0, r1 = (int(v) for v in np.floor(tiles.to_px(lo[0], lo[1])))
    c1, r0 = (int(v) for v in np.ceil(tiles.to_px(hi[0], hi[1])))
    c0, r0 = max(c0, 0), max(r0, 0)
    dop, dsm = (
        tiles.dop[r0 : r1 + 1, c0 : c1 + 1].copy(),
        tiles.dsm[r0 : r1 + 1, c0 : c1 + 1].copy(),
    )
    left, top = tiles.left + c0 * GSD - E0, tiles.top - r0 * GSD - N0
    bounds = (left, top - dsm.shape[0] * GSD, left + dsm.shape[1] * GSD, top)
    rtk = (
        fl.ins["gnss_status"][
            np.clip(np.searchsorted(fl.ins_t, fl.img_t), 0, len(fl.ins_t) - 1)
        ]
        == 2
    )
    return dict(
        flight=fl,
        origin=(E0, N0),
        dop=dop,
        dsm=dsm,
        bounds=bounds,
        Rs=Rs,
        Cs=Cs,
        valid=fl.ins_valid_at(fl.img_t),
        rtk=rtk,
        tiles=tiles.tiles,
    )


def prepare(scene, root, output, calibration=CALIB, *, preserve_inputs=False):
    """Write a scene with local XY and an INS reference in the same frame."""
    mapping = scene_map(scene, root, calibration)
    flight = mapping["flight"]
    output.mkdir(parents=True, exist_ok=True)
    images = output / "images"
    if not images.exists():
        images.symlink_to(
            (flight.dir / "cam_4" / "image_raw").resolve(), target_is_directory=True
        )
    width, height = flight.wh
    K = flight.K
    intrinsics = dict(
        width=width, height=height, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2]
    )
    rectification = dict(
        raw_K=K.tolist(),
        raw_distortion=flight.dist.ravel().tolist(),
        rectified_K=K.tolist(),
        width=width,
        height=height,
    )
    metadata = dict(
        width=width,
        height=height,
        frame_rate=10,
        num_frames=len(flight),
        image_ext=".png",
        dops={
            "current": dict(
                file="orthophoto.png",
                year=2026,
                bounds=mapping["bounds"],
                gsd=GSD,
                is_truedop=False,
            )
        },
    )
    meta_file = output / "meta.json"
    if meta_file.exists():
        metadata["dops"] = (
            json.loads(meta_file.read_text()).get("dops", {}) | metadata["dops"]
        )
    metadata["map_origin_xy"] = mapping["origin"]
    for name, data in (
        ("intrinsics", intrinsics),
        ("rectification", rectification),
        ("meta", metadata),
    ):
        path = output / (name + ".json")
        if not preserve_inputs or not path.exists():
            path.write_text(json.dumps(data, indent=2) + "\n")
    Image.fromarray(mapping["dop"]).save(output / "orthophoto.png", compress_level=1)
    np.savez_compressed(
        output / "dsm.npz", height=mapping["dsm"], bounds=mapping["bounds"], gsd=GSD
    )
    reference = output / "reference.npz"
    if not preserve_inputs or not reference.exists():
        _, R_utm, _, _ = world_to_utm_similarity(flight.ref, flight.P[flight.valid])
        R, C = flight.camera_pose(flight.img_t)
        truth = world_to_utm(flight.ref, C) - [*mapping["origin"], 0.0]
        np.savez_compressed(reference, C=truth, R=R_utm @ R)
    return mapping


def assemble_flight(scene, source):
    from .media import link

    if all((scene / filename).is_file() for filename in ("orthophoto.png", "dsm.npz")):
        link(scene / "images", source / scene.name / "cam_4" / "image_raw")
    else:
        prepare(scene.name, source, scene, preserve_inputs=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Prepare a MultiFly flight")
    parser.add_argument(
        "source", type=Path, help="MultiFly root with dop/ and dsm/ tiles"
    )
    parser.add_argument("flight", choices=FLIGHTS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calibration", type=Path, default=CALIB)
    args = parser.parse_args()
    prepare(args.flight, args.source, args.output, args.calibration)


if __name__ == "__main__":
    main()
