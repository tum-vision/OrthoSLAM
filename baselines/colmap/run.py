"""Run and georeference the colmap reconstruction."""

from baselines.colmap.larsson import register
from baselines.colmap.sfm import cameras, extract, reconstruct
from baselines.shared.align import camera_reference, fit_gcp
from baselines.shared.dop import align_render
from baselines.shared.image_registration import align_images
from orthoslam.input import load_arrays, load_surface
from orthoslam.matching import FlexGlueTurbo, RomaTurbo
from orthoslam.reconstruction import densify

import numpy as np
from baselines.shared.baseline import main


def align_colmap(args, scene, views):
    import pycolmap

    sfm = args.sfm or args.output / "sfm"
    if args.sfm:
        model_dir, image_dir = sfm / "model", sfm / "images"
        model = pycolmap.Reconstruction(model_dir)
    else:
        database, image_dir = extract(
            scene, views["requested"], sfm, args.vocabulary, args.cpu
        )
        model, model_dir = reconstruct(database, image_dir, sfm)
    cloud_path = sfm / "dense" / "fused.npz"
    if not cloud_path.is_file():
        densify(
            model, model_dir, image_dir, views["mvs_views"], cloud_path.parent, args.gpu
        )
    cloud, trajectory = load_arrays(cloud_path), cameras(model)
    prior, elevation = camera_reference(scene, trajectory["frames"][0], args.dataset)
    images = scene.images(kind="any")
    try:
        if args.dataset == "MultiFly":
            fit, matches = align_images(
                model,
                trajectory,
                images,
                image_dir,
                prior,
                FlexGlueTurbo(checkpoint=args.checkpoint),
                dense=cloud["xyz"],
            )
        else:
            fit, matches = align_render(
                trajectory,
                cloud,
                trajectory["image_size"],
                images,
                prior,
                elevation,
                RomaTurbo(),
            )
        if args.method == "colmap-larsson":
            if "bearings" not in matches:
                matches = align_images(
                    model,
                    trajectory,
                    images,
                    image_dir,
                    prior,
                    FlexGlueTurbo(checkpoint=args.checkpoint),
                    guide=fit,
                )
            use = np.linspace(
                0, len(matches["xy"]) - 1, min(4096, len(matches["xy"])), dtype=int
            )
            model, inliers, _ = register(
                matches["centers"][use], matches["bearings"][use], matches["xy"][use]
            )
            matches = {
                key: matches[key][use]
                for key in ("points", "xy", "centers", "bearings")
            }
            matches["inliers"] = inliers
            fit = model.scale, model.Q, model.t[:2]
        elif args.method == "colmap-gcp":
            fit = fit_gcp(
                matches["points"], matches["xy"], load_surface(scene.root / "dsm.npz")
            )
    finally:
        images.close()
    return trajectory, cloud, elevation, fit, matches


if __name__ == "__main__":
    main("colmap", align_colmap)
