"""Image-to-orthophoto feature matching and pose-guided map crops."""

import numpy as np

from .geometry import rays_world
from .images import SceneImages


class RomaTurbo:
    def __init__(self, setting="turbo"):
        import torch
        from romav2 import RoMaV2

        self.torch = torch
        self.model = RoMaV2()
        self.model.apply_setting(setting)
        self.setting = setting

    def use_setting(self, setting):
        previous = self.setting
        self.model.apply_setting(setting)
        self.setting = setting
        return previous

    def __call__(self, img_a, img_b, n=5000):
        preds = self.model.match(img_a, img_b)
        m, conf, _, _ = self.model.sample(preds, n)
        ka, kb = self.model.to_pixel_coordinates(
            m, img_a.shape[0], img_a.shape[1], img_b.shape[0], img_b.shape[1]
        )
        # Convert RoMa pixel centers to integer coordinates.
        return (
            ka.cpu().numpy().astype(np.float64) - 0.5,
            kb.cpu().numpy().astype(np.float64) - 0.5,
            conf.cpu().numpy(),
        )


class FlexGlueTurbo:
    """Optional FlexGlue image-to-map matcher with RomaTurbo's pixel convention."""

    def __init__(self, *, describe_resize=640, refine=False, checkpoint=None):
        import torch
        from flexglue import FlexGlue

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        weights = {"weights": str(checkpoint)} if checkpoint is not None else {}
        self.model = (
            FlexGlue(
                describe_resize=(describe_resize, describe_resize),
                refine=refine,
                **weights,
            )
            .eval()
            .to(self.device)
        )
        self.last_meta = None

    def __call__(self, img_a, img_b, n=5000):
        from flexglue.utils import pack_matches, rbd

        def tensor(image):
            array = np.ascontiguousarray(image.transpose(2, 0, 1))
            return (
                self.torch.from_numpy(array)
                .to(self.device, dtype=self.torch.float32)
                .div_(255)
            )

        with self.torch.inference_mode():
            pred = self.model.match_pair(
                tensor(img_a), tensor(img_b), max_num_samples=n
            )
            packed = rbd(pack_matches(pred))
            pairs = packed["matches"]
            a = packed["keypoints0"][pairs[:, 0]].cpu().numpy().astype(np.float64) - 0.5
            b = packed["keypoints1"][pairs[:, 1]].cpu().numpy().astype(np.float64) - 0.5
            confidence = packed["scores"].cpu().numpy()
            self.last_meta = {
                "covisibility_score": float(pred["covisibility_score"].item()),
                "sampled": int(len(pairs)),
            }
        return a, b, confidence


def _grid_pixels(w, h, n, margin=4):
    cols = max(int(np.sqrt(n * w / h)), 2)
    rows = max(int(n / cols), 2)
    xx, yy = np.meshgrid(
        np.linspace(margin, w - 1 - margin, cols), np.linspace(margin, h - 1 - margin, rows)
    )
    return np.column_stack([xx.ravel(), yy.ravel()])


def crop_from_estimate(
    scene: SceneImages, K, R, Cxy, agl, wh, margin=1.3, out_w=640, pad_m=10.0
):
    """Crop the orthophoto around the footprint on a plane AGL meters below the camera."""
    return scene.crop(*estimate_crop(K, R, Cxy, agl, wh, margin, pad_m), out_w)


def estimate_crop(K, R, Cxy, agl, wh, margin, pad_m):
    """Return the center, yaw, and half extents of the projected footprint."""
    x = _grid_pixels(wh[0], wh[1], 64, margin=0)
    d = rays_world(K, R, x)
    down = d[:, 2] < -0.05
    if down.sum() < 4:  # unusable rotation: generous square around the camera
        r = 1.5 * max(agl, 30.0)
        P = Cxy[None] + np.array([[-r, -r], [r, -r], [r, r], [-r, r]])
    else:
        t = agl / -d[down, 2]
        t = np.minimum(t, 6 * agl)  # cap near-horizon rays
        P = Cxy[None] + t[:, None] * d[down, :2]
    fwd = R @ np.array([1.0, 0, 0])
    yaw = np.arctan2(fwd[1], fwd[0])
    ctr = P.mean(0)
    c, s_ = np.cos(yaw), np.sin(yaw)
    loc = (P - ctr) @ np.array([[c, s_], [s_, -c]]).T
    hw = margin * np.abs(loc[:, 0]).max() + pad_m
    hh = margin * np.abs(loc[:, 1]).max() + pad_m
    return ctr, yaw, hw, hh
