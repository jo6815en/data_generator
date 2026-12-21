"""Generate scenes with independent camera images in global image-style XYZ.

Axes: +X right, +Y down, +Z depth. The ground plane is XZ and cylinders
extend from Y=0 toward negative Y. The module also exposes
``generate_scene_data`` for in-memory previews, such as the visualisation
notebook.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from camera_model import Camera3D, compute_visibility, create_camera
from cylinder_generator import generate_cylinders
from render import random_bark_color, render_camera_image
from visibility_labels import visible_projections
from vision import build_vision_matrix


IMAGE_SIZE = (128, 128)  # width, height
NUM_BINS = 128
CYLINDER_SETTINGS = dict(
    num=20, xmin=-12, xmax=12, zmin=-8, zmax=8,
    r_min=0.25, r_max=0.8, h=15.0,
)
CAMERA_SETTINGS = dict(
    camera_height=2.2, angle_jitter_deg=20,
    pitch_min_deg=-8.0, pitch_max_deg=8.0,
    min_cam_cyl_dist=0.02, max_cam_cyl_dist=8.0,
    near_tree_prob=0.35, near_tree_min_dist=0.05,
    near_tree_max_dist=0.50, min_visible=4,
    fov_min_deg=60.0, fov_max_deg=100.0,
)


def camera_to_dict(cam):
    """Serialize camera extrinsics with local rows right, down, forward."""
    rotation = np.stack([cam.right, cam.down, cam.dir], axis=0)
    return dict(
        position=cam.c.tolist(), R=rotation.tolist(),
        t=(-rotation @ cam.c).tolist(), K=np.eye(3).tolist(),
        theta_xz=float(cam.theta_xz), pitch=float(cam.pitch),
        fov_degrees=float(np.rad2deg(cam.fov)),
        right=cam.right.tolist(), down=cam.down.tolist(),
        forward=cam.dir.tolist(), up=cam.up.tolist(),
    )


def cylinders_to_dict(cylinders):
    return [dict(id=i, x=float(x), y=float(y), z=float(z),
                 r=float(radius), h=float(height))
            for i, (x, y, z, radius, height) in enumerate(cylinders)]


def generate_scene_data(
    scene_id=0,
    seed=0,
    min_images=4,
    max_images=20,
    min_pixels=1,
    min_fraction=0.0,
    min_visible_cylinders=2,
    cylinder_settings=None,
    camera_settings=None,
):
    """Generate one scene in memory, including images, cameras and labels."""
    if min_images < 1 or max_images < min_images:
        raise ValueError("Require 1 <= min_images <= max_images")
    if min_pixels < 1 or not 0 <= min_fraction <= 1:
        raise ValueError("Require min_pixels >= 1 and 0 <= min_fraction <= 1")
    if min_visible_cylinders < 1:
        raise ValueError("Require min_visible_cylinders >= 1")

    random.seed(seed)
    np.random.seed(seed)
    cyl_cfg = dict(CYLINDER_SETTINGS)
    cyl_cfg.update(cylinder_settings or {})
    cam_cfg = dict(CAMERA_SETTINGS)
    cam_cfg.update(camera_settings or {})
    if not (0 < cam_cfg["fov_min_deg"] <= cam_cfg["fov_max_deg"] < 180):
        raise ValueError("Require 0 < fov_min_deg <= fov_max_deg < 180")

    cylinders, bounds = generate_cylinders(**cyl_cfg)
    appearances = [
        dict(color=random_bark_color().tolist(),
             seed=random.randint(0, 1_000_000))
        for _ in cylinders
    ]
    background_seed = random.randint(0, 1_000_000)
    scene_fov_deg = random.uniform(
        cam_cfg["fov_min_deg"], cam_cfg["fov_max_deg"])
    num_images = int(np.random.randint(min_images, max_images + 1))
    scene = dict(
        schema_version=5, scene_id=scene_id, seed=seed,
        coordinate_system=dict(
            axes={"x": "right", "y": "down", "z": "global depth"},
            ground_plane="XZ", ground_y=0.0,
            cylinder_height_direction="negative Y",
            angle_definition="camera-local azimuth from +Z toward +X",
        ),
        cylinders_frame="world_xyz_image",
        cylinder_id_rule="index in cylinders list",
        cylinders=cylinders, bounds=bounds,
        appearances=appearances, background_seed=background_seed,
        settings=dict(
            image_size=list(IMAGE_SIZE),
            camera_fov_degrees_range=[cam_cfg["fov_min_deg"], cam_cfg["fov_max_deg"]],
            scene_fov_degrees=scene_fov_deg,
            num_images=num_images,
            num_bins=NUM_BINS,
            min_visible_pixels=min_pixels, min_visible_fraction=min_fraction,
            min_visible_cylinders=min_visible_cylinders,
            visibility_method="renderer_rectangle_id_map_v1",
            visible_fraction_denominator="clipped projected rectangle pixels",
            vision_columns=["occupancy", "radius", "radial_xz_depth", "cylinder_id"],
            bin_rule="uniform camera-local bearing bins from +Z toward +X; lower bound inclusive",
            projection_columns=["cylinder_id", "u_min", "u_max", "v_min", "v_max", "radial_xz_depth"],
            camera_axes=["right", "down", "forward"],
            image_projection="u=dot(P-C,right)/dot(P-C,forward); v_up=dot(P-C,up)/dot(P-C,forward)",
            cylinder_settings=cyl_cfg, camera_settings=cam_cfg,
            min_images=min_images, max_images=max_images,
        ),
        images=[],
    )

    position_jitter = float(cam_cfg.get("camera_position_jitter", 1.0))
    heading_jitter = float(cam_cfg.get("camera_heading_jitter_deg", 4.0))
    pitch_jitter = float(cam_cfg.get("camera_pitch_jitter_deg", 2.0))
    camera_cfg_for_scene = {
        key: value for key, value in cam_cfg.items()
        if key not in ("fov_min_deg", "fov_max_deg",
                       "camera_position_jitter", "camera_heading_jitter_deg",
                       "camera_pitch_jitter_deg")
    }
    camera_cfg_for_scene["fov_deg"] = scene_fov_deg
    fov_u = fov_v = float(np.tan(np.deg2rad(scene_fov_deg) / 2))
    anchor_cam = None
    anchor_near_tree_idx = None
    for image_id in range(num_images):
        for attempt in range(5000):
            if anchor_cam is None:
                cam, near_tree_idx = create_camera(
                    cylinders, bounds, **camera_cfg_for_scene)
            else:
                position = anchor_cam.c.copy()
                position[0] += random.uniform(-position_jitter, position_jitter)
                position[2] += random.uniform(-position_jitter, position_jitter)
                heading = anchor_cam.theta_xz + np.deg2rad(
                    random.uniform(-heading_jitter, heading_jitter))
                pitch = anchor_cam.pitch + np.deg2rad(
                    random.uniform(-pitch_jitter, pitch_jitter))
                cam = Camera3D(position, heading, pitch=pitch,
                               fov_deg=scene_fov_deg)
                near_tree_idx = anchor_near_tree_idx
                distances = [np.hypot(position[0] - x, position[2] - z) - radius
                             for x, y, z, radius, height in cylinders]
                if (min(distances) < camera_cfg_for_scene["min_cam_cyl_dist"]
                        or min(distances) > camera_cfg_for_scene["max_cam_cyl_dist"]):
                    continue
            projections = compute_visibility(cam, cylinders)
            kept, visibility, _ = visible_projections(
                projections, len(cylinders), image_size=IMAGE_SIZE,
                fov_u=fov_u, fov_v=fov_v,
                min_pixels=min_pixels, min_fraction=min_fraction)
            if len(kept) >= min_visible_cylinders:
                break
        else:
            raise RuntimeError(
                f"Could not sample a camera with {min_visible_cylinders} "
                "visible cylinders. Adjust camera/FOV settings or lower "
                "min_visible_cylinders."
            )

        if anchor_cam is None:
            anchor_cam = cam
            anchor_near_tree_idx = near_tree_idx

        vision_all = build_vision_matrix(
            projections, cylinders, num_bins=NUM_BINS,
            fov_degrees=scene_fov_deg, cam=cam)
        visible_ids = {p[0] for p in kept}
        filtered = [p for p in projections if p[0] in visible_ids]
        vision = build_vision_matrix(
            filtered, cylinders, num_bins=NUM_BINS,
            fov_degrees=scene_fov_deg, cam=cam)
        image = render_camera_image(
            projections, {}, image_size=IMAGE_SIZE,
            fov_u=fov_u, fov_v=fov_v, appearances=appearances,
            cam=cam, background_seed=background_seed)
        scene["images"].append(dict(
            image_id=image_id, camera=cam, camera_frame="world",
            fov_degrees=scene_fov_deg, image=image,
            vision=vision, vision_all=vision_all,
            visibility=visibility,
            world_projections=[list(p) for p in projections],
            near_tree_idx=near_tree_idx,
        ))
    return scene


def save_scene(scene, output_dir):
    """Write an in-memory scene to images/ and labels.json."""
    scene_dir = Path(output_dir) / f"scene_{scene['scene_id']:03d}"
    scene_dir.mkdir(parents=True, exist_ok=False)
    image_dir = scene_dir / "images"
    image_dir.mkdir()

    labels = {key: value for key, value in scene.items()
              if key not in ("images", "cylinders")}
    labels["cylinders"] = cylinders_to_dict(scene["cylinders"])
    labels["images"] = []
    for image_data in scene["images"]:
        image_id = image_data["image_id"]
        image_path = f"images/image_{image_id:03d}.png"
        Image.fromarray(image_data["image"]).save(scene_dir / image_path)
        labels["images"].append(dict(
            image_id=image_id, camera_frame="world",
            camera=camera_to_dict(image_data["camera"]),
            fov_degrees=image_data["fov_degrees"], image=image_path,
            vision=image_data["vision"].tolist(),
            vision_all=image_data["vision_all"].tolist(),
            visibility=image_data["visibility"],
            world_projections=image_data["world_projections"],
            near_tree_idx=image_data["near_tree_idx"],
        ))
    (scene_dir / "labels.json").write_text(json.dumps(labels, indent=2))
    return scene_dir


def generate_scene(scene_id, output, min_images, max_images,
                   min_pixels, min_fraction, seed):
    scene = generate_scene_data(
        scene_id=scene_id, seed=seed, min_images=min_images,
        max_images=max_images, min_pixels=min_pixels,
        min_fraction=min_fraction)
    scene_dir = save_scene(scene, output)
    return scene_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="dataset_visible_test")
    parser.add_argument("--num-scenes", type=int, default=2)
    parser.add_argument("--min-images", type=int, default=4)
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--min-visible-pixels", type=int, default=1)
    parser.add_argument("--min-visible-fraction", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.num_scenes < 1 or not 1 <= args.min_images <= args.max_images:
        parser.error("Require positive scene count and 1 <= min-images <= max-images")
    output = Path(args.output_dir)
    for scene_id in range(args.num_scenes):
        generate_scene(scene_id, output, args.min_images, args.max_images,
                       args.min_visible_pixels, args.min_visible_fraction,
                       args.seed + scene_id)


if __name__ == "__main__":
    main()
