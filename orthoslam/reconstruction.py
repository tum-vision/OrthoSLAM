"""Dense reconstruction using shared COLMAP inputs and fixed camera poses."""

from pathlib import Path
import shutil

import numpy as np


def triangulate(trajectory, database, images, output):
    import pycolmap

    poses = {
        int(f): (R, C) for f, R, C in zip(trajectory["frames"], trajectory["R"], trajectory["C"])
    }
    output.mkdir(parents=True, exist_ok=True)
    copied_database = output / "database.db"
    shutil.copyfile(database, copied_database)
    db = pycolmap.Database.open(copied_database)
    model = pycolmap.Reconstruction()
    expected = {}
    try:
        for camera in db.read_all_cameras():
            model.add_camera(camera)
        for rig in db.read_all_rigs():
            model.add_rig(rig)
        frames = {frame.frame_id: frame for frame in db.read_all_frames()}
        for image in db.read_all_images():
            index = int(Path(image.name).stem)
            if index not in poses:
                continue
            R, C = poses[index]
            if not np.isfinite(R).all() or not np.isfinite(C).all():
                continue
            frame = frames[image.frame_id]
            frame.rig_from_world = pycolmap.Rigid3d(pycolmap.Rotation3d(R.T), -R.T @ C)
            model.add_frame(frame)
            model.add_image(image)
            model.register_frame(frame.frame_id)
            expected[image.name] = R.T, -R.T @ C
    finally:
        db.close()
    if not expected:
        raise ValueError("No poses correspond to images in the COLMAP database")

    model_dir = output / "triangulated"
    model_dir.mkdir(exist_ok=True)
    model = pycolmap.triangulate_points(
        model, copied_database, images, model_dir, clear_points=True, refine_intrinsics=False
    )
    for image in model.images.values():
        if image.has_pose:
            rotation, translation = expected[image.name]
            actual = image.cam_from_world()
            if not np.allclose(
                actual.rotation.matrix(), rotation, atol=1e-6, rtol=0
            ) or not np.allclose(actual.translation, translation, atol=1e-6, rtol=0):
                raise RuntimeError(f"Triangulation changed the fixed pose of {image.name}")
    return model, model_dir


def densify(model, model_dir, images, views, output, gpu="0"):
    import pycolmap

    registered = {im.name: im for im in model.images.values() if im.has_pose}
    names = [f"{int(frame):06d}.jpg" for frame in views if f"{int(frame):06d}.jpg" in registered]
    if len(names) < 2:
        raise ValueError("Dense reconstruction needs at least two registered views")
    if output.exists():
        raise FileExistsError(f"Use a new dense directory: {output}")
    pycolmap.undistort_images(output, model_dir, images, image_names=names)
    dense_model = pycolmap.Reconstruction(output / "sparse")
    first_camera = dense_model.images[next(iter(dense_model.reg_image_ids()))]
    origin = first_camera.projection_center()
    dense_model.transform(pycolmap.Sim3d(1.0, pycolmap.Rotation3d(), -origin))
    dense_model.write(output / "sparse")
    observed = {
        name: {p.point3D_id for p in registered[name].points2D if p.has_point3D()} for name in names
    }
    pairs = []
    for name in names:
        candidates = sorted(
            ((len(observed[name] & observed[other]), other) for other in names if other != name),
            reverse=True,
        )
        sources = [other for count, other in candidates if count][:20]
        if sources:
            pairs.extend((name, ", ".join(sources)))
    if not pairs:
        raise RuntimeError("No overlap between the requested MVS views")
    stereo = output / "stereo"
    (stereo / "patch-match.cfg").write_text("\n".join(pairs) + "\n")
    (stereo / "fusion.cfg").write_text("\n".join(names) + "\n")
    pycolmap.patch_match_stereo(
        output, options=pycolmap.PatchMatchOptions(geom_consistency=True, gpu_index=gpu)
    )
    fused = pycolmap.stereo_fusion(
        output / "fused.ply",
        output,
        input_type="geometric",
        output_type="ply",
        options=pycolmap.StereoFusionOptions(num_threads=4),
    )
    xyz = np.asarray([p.xyz for p in fused.points3D.values()]).reshape(-1, 3) + origin
    rgb = np.asarray([p.color for p in fused.points3D.values()], dtype=np.uint8).reshape(-1, 3)
    np.savez_compressed(output / "fused.npz", xyz=xyz, rgb=rgb)
    return xyz


def height_metrics(points, support, reference):
    """Rasterize the highest point in each 25 cm reference cell."""
    errors = []
    cells = 0
    for tile in support["tiles"]:
        index = tile["index"]
        mask, height = reference[f"t{index}_omega"], reference[f"t{index}_zref"]
        n = round(tile["size"] / 0.25)
        if mask.shape != (n, n) or height.shape != (n, n):
            raise ValueError("Reference height and support shapes do not match the tile")
        x = np.floor((points[:, 0] - tile["x0"]) / 0.25).astype(int)
        y = n - 1 - np.floor((points[:, 1] - tile["y0"]) / 0.25).astype(int)
        inside = (x >= 0) & (x < n) & (y >= 0) & (y < n) & np.isfinite(points[:, 2])
        values = np.full((n, n), -np.inf)
        np.maximum.at(values, (y[inside], x[inside]), points[inside, 2])
        valid = mask.astype(bool) & np.isfinite(values)
        errors.append(np.abs(values[valid] - height[valid]))
        cells += int(mask.sum())
    if not cells:
        raise ValueError("No reference cells")
    errors = np.concatenate(errors)
    return dict(
        e_h_m=float(np.median(errors)) if len(errors) else None,
        c_1_percent=100 * float((errors < 1).sum()) / cells,
        coverage_percent=100 * len(errors) / cells,
    )
