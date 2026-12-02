from types import SimpleNamespace
import numpy as np
from .. import orthoslam_system as ortho_init
from orthoslam.geometry import hom
from orthoslam.matching import crop_from_estimate


def _result(id, success, x, XY):
    return SimpleNamespace(id=id, success=success, x=x, XY=XY)


osys = SimpleNamespace(
    MatchResult=_result,
    ransac_ortho=ortho_init.ransac_ortho,
    refine_ortho_prior=ortho_init.refine_ortho_prior,
    refine_ortho_weighted=ortho_init.refine_ortho_weighted,
)


class DopMatcher:
    def __init__(self, imgs, roma, K, wh, dsm=None, kf_match=None):
        self.imgs, self.roma, self.K, self.wh, self.dsm, self.kf_match = (
            imgs,
            roma,
            K,
            wh,
            dsm,
            kf_match,
        )
        self.times = []
        self.stats = []  # per kf_match request: counts, crop widths (m), RoMa pass times (s)

    def two_pass_crop(self, im, crop, A, min_share, first_conf=0.5, margin=0.15):
        """The part of a DOP crop the confident turbo matches land in (2 - 98 % quantiles, margin per side, not finer
        than the DOP), or the crop itself when the confident share of the turbo pixels is below min_share."""
        prev = self.roma.use_setting("turbo")
        preds = self.roma.model.match(im, crop)
        self.roma.use_setting(prev)
        w = preds["warp_AB"][0].cpu().numpy().reshape(-1, 2)
        keep = (preds["overlap_AB"][0].cpu().numpy().reshape(-1) >= first_conf) & (
            np.abs(w).max(axis=1) < 1
        )
        if keep.sum() < 100 or keep.mean() < min_share:
            return crop, A
        size = np.array([crop.shape[1], crop.shape[0]])
        u = (w[keep] + 1) / 2 * size
        lo, hi = np.quantile(u, [0.02, 0.98], axis=0)
        half = np.minimum((0.5 + margin) * (hi - lo), size / 2)
        mid = np.clip((lo + hi) / 2, half, size - half)
        hw, hh = half * np.linalg.norm(A[:, 0])
        limit = 320 * self.imgs.gsd
        if max(hw, hh) < limit:
            hw, hh = np.array([hw, hh]) * limit / max(hw, hh)
        out_w = 640 if hw >= hh else int(round(640 * hw / hh))
        return self.imgs.crop(
            A @ np.r_[mid, 1.0], np.arctan2(A[1, 0], A[0, 0]), hw, hh, out_w
        )

    def first_pose(
        self,
        im,
        R,
        Cxy,
        agl,
        pad_m,
        roma_setting="turbo",
        n=5000,
        keep=1.0,
        min_share=None,
        iters=1000,
        seed=0,
        crop=None,
        refine="prior",
        weight_power=2.0,
    ):
        """First-frame matches and pose from the image and the DOP alone: the prior only places the crop. min_share: two-pass
        crop with this confident share; keep: the share of the matches with the largest precision trace; crop: (image, A) as
        SceneImages.crop, found without any prior (orthostereo.dop_init), instead of the crop around R, Cxy, agl.
        refine: 'prior' = refine_ortho_prior on the RANSAC inliers (tilt prior off); 'weighted' = refine_ortho_weighted:
        3 x (inliers among all n samples at 4 px, refinement weighted by (precision trace / mean) ** weight_power), RANSAC
        unchanged. The returned MatchResult is the same in both. Returns
        (MatchResult, R, Cxy), the pose None without 5 inliers."""
        if refine not in ("prior", "weighted"):
            raise ValueError(f"refine: prior or weighted, not {refine!r}")
        prev = self.roma.use_setting(roma_setting)
        try:
            crop, A = (
                crop
                if crop is not None
                else crop_from_estimate(
                    self.imgs,
                    self.K,
                    R,
                    np.asarray(Cxy)[:2],
                    max(agl, 10.0),
                    self.wh,
                    pad_m=pad_m,
                )
            )
            if min_share is not None:
                crop, A = self.two_pass_crop(im, crop, A, min_share)
            preds = self.roma.model.match(im, crop)
            self.roma.torch.manual_seed(seed)
            self.roma.torch.cuda.manual_seed_all(seed)
            mm, _, p0, p1 = self.roma.model.sample(preds, n)
            ka, kb = self.roma.model.to_pixel_coordinates(
                mm, im.shape[0], im.shape[1], crop.shape[0], crop.shape[1]
            )
        finally:
            self.roma.use_setting(prev)
        ka, kb = (
            ka.cpu().numpy().astype(np.float64) - 0.5,
            kb.cpu().numpy().astype(np.float64) - 0.5,
        )
        x = (ka + 0.5) * np.array(
            [self.wh[0] / im.shape[1], self.wh[1] / im.shape[0]]
        ) - 0.5
        XY = hom(kb) @ A.T
        trace = None
        if keep < 1 or refine == "weighted":
            if p0 is None:
                raise ValueError(
                    f"RoMa setting {roma_setting} returns no precision (keep < 1 / refine weighted)"
                )
            trace = (p0[:, 0] + p1[:, 1]).cpu().numpy().astype(np.float64)
        x_all, XY_all = np.ascontiguousarray(x), np.ascontiguousarray(XY)
        if keep < 1:
            i = np.sort(np.argsort(-trace)[: max(8, int(round(keep * len(x))))])
            x, XY = x[i], XY[i]
        x, XY = np.ascontiguousarray(x), np.ascontiguousarray(XY)
        res = osys.MatchResult(-1, True, x, XY)
        pose = osys.ransac_ortho(self.K, x, XY, 4.0, iters, seed)
        if pose is None or np.asarray(pose[2]).sum() < 5:
            return res, None, None
        if refine == "weighted":
            out = osys.refine_ortho_weighted(
                self.K,
                x_all,
                XY_all,
                (trace / trace.mean()) ** weight_power,
                pose[0],
                pose[1],
                4.0,
                3,
            )
            return (res, None, None) if out is None else (res, out[0], out[1])
        inl = np.asarray(pose[2])
        R1, C1 = osys.refine_ortho_prior(
            self.K, x[inl], XY[inl], pose[0], pose[1], np.eye(3), 1e4, 1.0
        )  # no tilt prior
        return res, R1, C1
