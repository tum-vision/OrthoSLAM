"""Calibrated COLMAP reconstruction shared by the geometric baselines."""

from pathlib import Path

import numpy as np
from PIL import Image


def export_images(scene, frames, images, scale=0.5):
    images.mkdir(parents=True, exist_ok=True)
    source = scene.images(include_map=False)
    width, height = (round(v * scale) for v in scene.size)
    try:
        for frame in frames:
            image = Image.fromarray(source.frame(int(frame)))
            image.resize((width, height), Image.Resampling.LANCZOS).save(
                images / f"{int(frame):06d}.jpg", quality=95
            )
    finally:
        source.close()
    K = scene.K.copy()
    K[:2, :2] *= scale
    K[:2, 2] = (K[:2, 2] + 0.5) * scale - 0.5
    return K


def extract(scene, frames, output, vocabulary=None, cpu=False):
    import pycolmap

    images = output / "images"
    database = output / "database.db"
    if database.exists():
        raise FileExistsError(f"Use a new reconstruction directory: {output}")
    K = export_images(scene, frames, images)
    parameters = (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    reader = pycolmap.ImageReaderOptions(
        camera_model="PINHOLE", camera_params=",".join(map(str, parameters))
    )
    options = pycolmap.FeatureExtractionOptions()
    options.sift.max_num_features = 8192
    device = pycolmap.Device.cpu if cpu else pycolmap.Device.cuda
    pycolmap.extract_features(
        database,
        images,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=options,
        device=device,
    )
    if len(frames) <= 300:
        pycolmap.match_exhaustive(database, device=device)
    else:
        if vocabulary is None or not Path(vocabulary).is_file():
            raise ValueError(
                "Supply the COLMAP vocabulary tree for flights with more than 300 views"
            )
        options = pycolmap.SequentialPairingOptions(
            overlap=10,
            quadratic_overlap=True,
            loop_detection=True,
            loop_detection_period=10,
            vocab_tree_path=vocabulary,
        )
        pycolmap.match_sequential(database, pairing_options=options, device=device)
    return database, images


def reconstruct(database, images, output):
    import pycolmap

    sparse = output / "sparse"
    sparse.mkdir(exist_ok=True)
    options = pycolmap.IncrementalPipelineOptions(
        ba_refine_focal_length=False,
        ba_refine_principal_point=False,
        ba_refine_extra_params=False,
    )
    models = pycolmap.incremental_mapping(database, images, sparse, options)
    if not models:
        raise RuntimeError("COLMAP did not reconstruct a model")
    model = max(
        models.values(), key=lambda reconstruction: reconstruction.num_reg_images()
    )
    folder = output / "model"
    folder.mkdir(exist_ok=True)
    model.write(folder)
    return model, folder


def cameras(model, frame_id=None):
    if frame_id is None:
        frame_id = lambda name: int(Path(name).stem)
    images = sorted(
        (image for image in model.images.values() if image.has_pose),
        key=lambda image: frame_id(image.name),
    )
    if not images:
        raise ValueError("The reconstruction has no registered images")
    camera = model.cameras[images[0].camera_id]
    return dict(
        K=camera.calibration_matrix(),
        image_size=np.array([camera.width, camera.height]),
        frames=np.array([frame_id(image.name) for image in images]),
        C=np.array([image.projection_center() for image in images]),
        R=np.array([image.cam_from_world().rotation.matrix().T for image in images]),
        sparse_xyz=np.array([point.xyz for point in model.points3D.values()]),
    )
