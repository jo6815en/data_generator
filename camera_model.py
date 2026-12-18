"""Camera and projection model using image-style global coordinates.

Global axes are +X right, +Y down and +Z depth. The ground plane is XZ,
cylinders stand at Y=0 and extend toward negative Y. Camera headings are
angles from global +Z toward +X; positive pitch looks upward (toward -Y).
"""
import random

import numpy as np


def _wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Camera3D:
    def __init__(self, position, theta_xz, pitch=0.0, fov_deg=90):
        self.c = np.asarray(position, dtype=float)
        self.theta_xz = float(theta_xz)
        self.pitch = float(pitch)

        sin_t, cos_t = np.sin(self.theta_xz), np.cos(self.theta_xz)
        self.right = np.array([cos_t, 0.0, -sin_t])
        forward_xz = np.array([sin_t, 0.0, cos_t])
        self.dir = (np.cos(self.pitch) * forward_xz
                    + np.sin(self.pitch) * np.array([0.0, -1.0, 0.0]))
        self.dir /= np.linalg.norm(self.dir)
        self.up = np.cross(self.right, self.dir)
        self.up /= np.linalg.norm(self.up)
        self.down = -self.up
        self.fov = np.deg2rad(fov_deg)


def create_camera_pair(
    cylinders,
    bounds,
    seed=None,
    camera_distance=2.0,
    angle_jitter_deg=20,
    pitch_min_deg=-10.0,
    pitch_max_deg=10.0,
    pad=2.0,
    min_cam_cyl_dist=0.05,
    max_cam_cyl_dist=7.0,
    min_visible=4,
    max_tries=5000,
    camera_height=1.7,
    near_tree_prob=0.4,
    near_tree_min_dist=0.05,
    near_tree_max_dist=0.5,
    fov_min_deg=60.0,
    fov_max_deg=100.0,
    fov_deg=None,
):
    """Sample a stereo pair in XZ, with independent headings near global +Z.

    Pass ``fov_deg`` to keep a scene-wide FOV; otherwise it is sampled for
    each pair from ``fov_min_deg`` to ``fov_max_deg``.
    """
    if seed is not None:
        random.seed(seed)
    if not cylinders:
        raise ValueError("At least one cylinder is required")
    if not (0 < fov_min_deg <= fov_max_deg < 180):
        raise ValueError("Require 0 < fov_min_deg <= fov_max_deg < 180")
    if fov_deg is not None and not (0 < fov_deg < 180):
        raise ValueError("Require 0 < fov_deg < 180")

    xmin, xmax, zmin, zmax = bounds
    unpacked = []
    for cyl in cylinders:
        if len(cyl) == 5:
            x, y, z, radius, height = cyl
        elif len(cyl) == 4:
            x, z, radius, height = cyl
            y = 0.0
        else:
            raise ValueError(f"Unexpected cylinder format: {cyl}")
        unpacked.append((x, y, z, radius, height))

    def valid_camera_position(position):
        distances = [np.hypot(position[0] - x, position[2] - z) - radius
                     for x, y, z, radius, height in unpacked]
        return (min(distances) >= min_cam_cyl_dist
                and min(distances) <= max_cam_cyl_dist)

    def sample_heading():
        """Point near global +Z with an independent random yaw per camera."""
        return np.deg2rad(random.uniform(-angle_jitter_deg, angle_jitter_deg))

    near_tree_mode = random.random() < near_tree_prob
    near_tree_idx = None
    for _ in range(max_tries):
        if near_tree_mode:
            near_tree_idx = random.randrange(len(unpacked))
            tx, ty, tz, radius, _ = unpacked[near_tree_idx]
            phi = random.uniform(0, 2 * np.pi)
            surface_dist = random.uniform(near_tree_min_dist, near_tree_max_dist)
            distance = radius + surface_dist
            pair_center = np.array([
                tx + distance * np.sin(phi),
                -camera_height,
                tz + distance * np.cos(phi),
            ])
            tangent = np.array([np.cos(phi), 0.0, -np.sin(phi)])
            offset = tangent * camera_distance
        else:
            pair_center = np.array([
                random.uniform(xmin - pad, xmax + pad),
                -camera_height,
                random.uniform(zmin - pad, zmax + pad),
            ])
            angle = random.uniform(0, 2 * np.pi)
            offset = np.array([
                np.sin(angle) * camera_distance,
                0.0,
                np.cos(angle) * camera_distance,
            ])

        cam1_pos = pair_center - 0.5 * offset
        cam2_pos = pair_center + 0.5 * offset
        if not valid_camera_position(cam1_pos) or not valid_camera_position(cam2_pos):
            continue

        heading1, heading2 = sample_heading(), sample_heading()
        # A supplied scene FOV is shared by all pairs; otherwise sample per pair.
        pair_fov_deg = (float(fov_deg) if fov_deg is not None
                        else random.uniform(fov_min_deg, fov_max_deg))

        pitch = np.deg2rad(random.uniform(pitch_min_deg, pitch_max_deg))
        cam1 = Camera3D(cam1_pos, heading1, pitch=pitch, fov_deg=pair_fov_deg)
        cam2 = Camera3D(cam2_pos, heading2, pitch=pitch, fov_deg=pair_fov_deg)
        if (len(compute_visibility(cam1, cylinders)) >= min_visible
                and len(compute_visibility(cam2, cylinders)) >= min_visible):
            return cam1, cam2, near_tree_idx

    raise RuntimeError(
        "Could not sample a valid camera pair. Try lowering min_cam_cyl_dist, "
        "lowering min_visible, increasing max_cam_cyl_dist or pad, "
        "or increasing max_tries."
    )


def compute_camera_pair(*args, **kwargs):
    return create_camera_pair(*args, **kwargs)


def create_camera(
    cylinders,
    bounds,
    seed=None,
    angle_jitter_deg=20,
    pitch_min_deg=-10.0,
    pitch_max_deg=10.0,
    pad=2.0,
    min_cam_cyl_dist=0.05,
    max_cam_cyl_dist=7.0,
    min_visible=4,
    max_tries=5000,
    camera_height=1.7,
    near_tree_prob=0.4,
    near_tree_min_dist=0.05,
    near_tree_max_dist=0.5,
    fov_deg=90.0,
):
    """Sample one world-coordinate camera that sees enough cylinders."""
    if seed is not None:
        random.seed(seed)
    if not cylinders:
        raise ValueError("At least one cylinder is required")
    if not (0 < fov_deg < 180):
        raise ValueError("Require 0 < fov_deg < 180")

    xmin, xmax, zmin, zmax = bounds
    unpacked = []
    for cyl in cylinders:
        if len(cyl) == 5:
            x, y, z, radius, height = cyl
        elif len(cyl) == 4:
            x, z, radius, height = cyl
            y = 0.0
        else:
            raise ValueError(f"Unexpected cylinder format: {cyl}")
        unpacked.append((x, y, z, radius, height))

    def valid_position(position):
        distances = [np.hypot(position[0] - x, position[2] - z) - radius
                     for x, y, z, radius, height in unpacked]
        return (min(distances) >= min_cam_cyl_dist
                and min(distances) <= max_cam_cyl_dist)

    near_tree_mode = random.random() < near_tree_prob
    near_tree_idx = None
    for _ in range(max_tries):
        if near_tree_mode:
            near_tree_idx = random.randrange(len(unpacked))
            tx, ty, tz, radius, _ = unpacked[near_tree_idx]
            phi = random.uniform(0, 2 * np.pi)
            surface_dist = random.uniform(near_tree_min_dist, near_tree_max_dist)
            distance = radius + surface_dist
            position = np.array([
                tx + distance * np.sin(phi), -camera_height,
                tz + distance * np.cos(phi),
            ])
        else:
            position = np.array([
                random.uniform(xmin - pad, xmax + pad), -camera_height,
                random.uniform(zmin - pad, zmax + pad),
            ])
        if not valid_position(position):
            continue

        heading = np.deg2rad(random.uniform(-angle_jitter_deg, angle_jitter_deg))
        pitch = np.deg2rad(random.uniform(pitch_min_deg, pitch_max_deg))
        cam = Camera3D(position, heading, pitch=pitch, fov_deg=fov_deg)
        if len(compute_visibility(cam, cylinders)) >= min_visible:
            return cam, near_tree_idx

    raise RuntimeError(
        "Could not sample a valid camera. Try lowering min_cam_cyl_dist, "
        "lowering min_visible, increasing max_cam_cyl_dist or pad, "
        "or increasing max_tries."
    )


def project_point(cam, point):
    """Project a 3D point to normalized image coordinates (u right, v up)."""
    p = np.asarray(point, dtype=float) - cam.c
    depth = np.dot(p, cam.dir)
    if depth <= 0:
        return None
    return np.array([np.dot(p, cam.right) / depth,
                     np.dot(p, cam.up) / depth]), depth


def project_cylinder(cam, cylinder):
    """Project a vertical cylinder represented in the global XZ ground plane."""
    if len(cylinder) == 5:
        x, y, z, radius, height = cylinder
    elif len(cylinder) == 4:
        x, z, radius, height = cylinder
        y = 0.0
    else:
        raise ValueError(f"Unexpected cylinder format: {cylinder}")

    rel_xz = np.array([x - cam.c[0], z - cam.c[2]], dtype=float)
    distance = np.linalg.norm(rel_xz)
    if distance <= radius + 1e-6:
        return None

    bearing = np.arctan2(rel_xz[0], rel_xz[1])
    beta = _wrap_to_pi(bearing - cam.theta_xz)
    alpha = np.arcsin(np.clip(radius / distance, 0.0, 1.0))
    eps = 1e-4
    u_min = np.tan(np.clip(beta - alpha, -np.pi / 2 + eps, np.pi / 2 - eps))
    u_max = np.tan(np.clip(beta + alpha, -np.pi / 2 + eps, np.pi / 2 - eps))
    u_min, u_max = sorted((u_min, u_max))

    bottom = np.array([x, y, z], dtype=float)
    top = np.array([x, y - height, z], dtype=float)
    res_bottom = project_point(cam, bottom)
    res_top = project_point(cam, top)
    if res_bottom is None and res_top is None:
        return None

    vs = [r[0][1] for r in (res_bottom, res_top) if r is not None]
    large = 1e4
    v_min = -large if res_top is None else min(vs)
    v_max = large if res_bottom is None else max(vs)
    return u_min, u_max, v_min, v_max, distance


def compute_visibility(cam, cylinders, fov_u=None, fov_v=None):
    if fov_u is None:
        fov_u = np.tan(cam.fov / 2)
    if fov_v is None:
        fov_v = np.tan(cam.fov / 2)
    projections = []
    for idx, cylinder in enumerate(cylinders):
        result = project_cylinder(cam, cylinder)
        if result is None:
            continue
        u_min, u_max, v_min, v_max, depth = result
        if (u_max < -fov_u or u_min > fov_u
                or v_max < -fov_v or v_min > fov_v):
            continue
        projections.append((idx, u_min, u_max, v_min, v_max, depth))
    return projections


def compute_projections(cam1, cam2, cylinders):
    return compute_visibility(cam1, cylinders), compute_visibility(cam2, cylinders)


def in_fov(cam, point):
    p = np.asarray(point, dtype=float) - cam.c
    norm = np.linalg.norm(p)
    if norm < 1e-6:
        return False
    angle = np.arccos(np.clip(np.dot(p, cam.dir) / norm, -1.0, 1.0))
    return angle < cam.fov / 2


def get_relative_pose(cam1_n, cam2_n):
    """Return camera 2 pose and extrinsics in camera-1 coordinates."""
    basis2 = np.column_stack([cam2_n.right, -cam2_n.up, cam2_n.dir])
    rotation = basis2.T
    translation = -rotation @ cam2_n.c
    return {
        "cam2_in_cam1": {
            "c": cam2_n.c.copy(), "dir": cam2_n.dir.copy(),
            "up": cam2_n.up.copy(), "right": cam2_n.right.copy(),
            "theta_xz": cam2_n.theta_xz,
        },
        "R_cam1_to_cam2": rotation,
        "t_cam1_to_cam2": translation,
    }


def transform_scene_to_cam1(cam1, cam2, cylinders):
    """Rotate/translate a world scene so Cam1 is at XZ origin facing +Z."""
    theta = cam1.theta_xz
    sin_t, cos_t = np.sin(theta), np.cos(theta)

    def transform_xz(x, z):
        dx, dz = x - cam1.c[0], z - cam1.c[2]
        return cos_t * dx - sin_t * dz, sin_t * dx + cos_t * dz

    cam1_t = Camera3D([0.0, cam1.c[1], 0.0], 0.0,
                      pitch=cam1.pitch, fov_deg=np.rad2deg(cam1.fov))
    cam2_x, cam2_z = transform_xz(cam2.c[0], cam2.c[2])
    heading2 = _wrap_to_pi(cam2.theta_xz - theta)
    cam2_t = Camera3D([cam2_x, cam2.c[1], cam2_z], heading2,
                      pitch=cam2.pitch, fov_deg=np.rad2deg(cam2.fov))

    transformed = []
    for cylinder in cylinders:
        if len(cylinder) == 5:
            x, y, z, radius, height = cylinder
        else:
            x, z, radius, height = cylinder
            y = 0.0
        x_t, z_t = transform_xz(x, z)
        transformed.append((x_t, y, z_t, radius, height))
    return cam1_t, cam2_t, transformed
