"""Run and georeference the vidmap reconstruction."""

from baselines.colmap.sfm import cameras
from baselines.shared.align import camera_reference
from baselines.shared.image_registration import align_images
from baselines.vidmap.reconstruction import reconstruct_video
from orthoslam.matching import RomaTurbo
from baselines.shared.baseline import main


def align_vidmap(args, scene, views):
    import pycolmap

    model_dir, image_dir, frame_id = reconstruct_video(
        scene,
        range(views["start"], views["end"]),
        args.checkout,
        args.python,
        args.output,
    )
    model = pycolmap.Reconstruction(model_dir)
    trajectory = cameras(model, frame_id)
    prior, elevation = camera_reference(scene, trajectory["frames"][0], args.dataset)
    images = scene.images(kind="any")
    try:
        fit, matches = align_images(
            model,
            trajectory,
            images,
            image_dir,
            prior,
            RomaTurbo(),
            fixed_tilt=args.dataset == "MultiFly",
            frame_id=frame_id,
        )
    finally:
        images.close()
    return trajectory, None, elevation, fit, matches


if __name__ == "__main__":
    main("vidmap", align_vidmap)
