"""Angular vision matrices using camera-local bearings.

Local +Z points forward and local +X points right. Angles are measured from
camera-forward +Z toward +X. Matrix columns are occupancy, cylinder radius,
radial XZ depth and cylinder ID.
"""
import math

import numpy as np


def _wrap_to_pi(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def image_u_to_polar_theta(u, camera_theta_xz):
    """Map image u (positive right) to global angle from +Z toward +X."""
    return camera_theta_xz + math.atan(u)


def angle_to_bin(theta, num_bins=128, fov_degrees=90.0, theta_center=0.0):
    fov = math.radians(fov_degrees)
    theta_rel = _wrap_to_pi(theta - theta_center)
    if theta_rel < -0.5 * fov or theta_rel >= 0.5 * fov:
        return None
    return int((theta_rel + 0.5 * fov) / (fov / num_bins))


def build_vision_matrix(projections, cylinders, num_bins=32,
                        fov_degrees=90.0, cam=None):
    """Build bins in the camera-local frame, with forward along local +Z.

    Cylinder ground-center points are transformed into camera right/forward
    coordinates; local bearing is measured from +Z toward +X.
    """
    if cam is None:
        raise ValueError("cam is required for camera-local bearing bins")
    mat = np.zeros((num_bins, 4), dtype=np.float32)
    mat[:, 3] = -1

    for idx, u_min, u_max, v_min, v_max, depth in projections:
        cyl = cylinders[idx]
        if len(cyl) == 5:
            x, y, z, radius, _ = cyl
        else:
            x, z, radius, _ = cyl
            y = 0.0
        delta = np.asarray([x, y, z], dtype=float) - cam.c
        local_x = float(np.dot(delta, cam.right))
        local_z = float(np.dot(delta, cam.dir))
        theta_local = math.atan2(local_x, local_z)
        bin_id = angle_to_bin(theta_local, num_bins, fov_degrees, 0.0)
        if bin_id is None:
            continue
        if mat[bin_id, 0] == 0 or depth < mat[bin_id, 2]:
            mat[bin_id] = (1.0, radius, depth, idx)
    return mat


def build_vision_pair(proj1, proj2, cylinders, num_bins=32,
                      fov_degrees=90.0, cam1=None, cam2=None):
    mat1 = build_vision_matrix(proj1, cylinders, num_bins, fov_degrees, cam1)
    mat2 = build_vision_matrix(proj2, cylinders, num_bins, fov_degrees, cam2)
    return mat1, mat2
