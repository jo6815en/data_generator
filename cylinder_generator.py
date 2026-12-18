"""Randomly generate non-overlapping vertical cylinders in the global XZ plane.

Coordinates use image-style world axes: +X is right, +Y points down, and +Z is
the global depth axis. Cylinders rest on the ground plane Y=0 and extend toward
negative Y. A cylinder is represented as (x, y, z, radius, height).
"""
import random

import numpy as np


def is_overlapping(x, z, radius, cylinders):
    """Return whether a new footprint overlaps an existing XZ footprint."""
    for cyl in cylinders:
        cx, _, cz, cr, _ = cyl
        if np.hypot(x - cx, z - cz) < radius + cr:
            return True
    return False


def generate_cylinders(
    num=5,
    xmin=-2,
    xmax=6,
    zmin=-3,
    zmax=3,
    r_min=0.3,
    r_max=0.8,
    h=8.0,
    seed=None,
):
    """Generate cylinders in XZ; return cylinders and (xmin, xmax, zmin, zmax)."""
    if seed is not None:
        random.seed(seed)

    cylinders = []
    while len(cylinders) < num:
        radius = random.uniform(r_min, r_max)
        x = random.uniform(xmin + radius, xmax - radius)
        z = random.uniform(zmin + radius, zmax - radius)
        if not is_overlapping(x, z, radius, cylinders):
            cylinders.append((x, 0.0, z, radius, h))

    return cylinders, (xmin, xmax, zmin, zmax)
