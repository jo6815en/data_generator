"""Plot helpers for scenes whose ground plane is the global XZ plane."""
import matplotlib.pyplot as plt
import numpy as np


def _xz_position(cam):
    return np.array([cam.c[0], cam.c[2]], dtype=float)


def _xz_forward(cam):
    direction = np.array([cam.dir[0], cam.dir[2]], dtype=float)
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 1e-12 else direction


def draw_camera(ax, cam, color, arrow_len=1.5, marker_size=45, label=None):
    xz = _xz_position(cam)
    direction = _xz_forward(cam)
    if np.linalg.norm(direction) < 1e-12:
        return
    ax.scatter(xz[0], xz[1], s=marker_size, color=color, zorder=5)
    ax.annotate(
        "", xy=xz + direction * arrow_len, xytext=xz,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=18),
        zorder=6,
    )
    if label is not None:
        ax.text(xz[0], xz[1], label, color=color, fontsize=10,
                ha="left", va="bottom")


def draw_fov_cone(ax, cam, fov_u, length=5.0, color="black"):
    """Draw horizontal FOV rays in XZ; fov_u is tan(horizontal_half_fov)."""
    origin = _xz_position(cam)
    heading = cam.theta_xz
    half_angle = np.arctan(fov_u)
    edge_angles = (heading - half_angle, heading + half_angle)
    edges = [origin + length * np.array([np.sin(a), np.cos(a)])
             for a in edge_angles]
    ax.plot([origin[0], edges[0][0]], [origin[1], edges[0][1]],
            linestyle="--", color=color)
    ax.plot([origin[0], edges[1][0]], [origin[1], edges[1][1]],
            linestyle="--", color=color)
    ax.fill([origin[0], edges[0][0], edges[1][0]],
            [origin[1], edges[0][1], edges[1][1]], color=color, alpha=0.1)


def plot_top_view_scene(ax, cylinders, cam1, cam2, colors=None,
                        pad=0.5, title="Top view (XZ)"):
    """Plot cylinders and cameras in the global XZ ground plane."""
    if colors is None:
        colors = [f"C{i % 10}" for i in range(len(cylinders))]

    xs, zs = [], []
    for cyl in cylinders:
        if len(cyl) == 5:
            x, y, z, radius, height = cyl
        elif len(cyl) == 4:
            x, z, radius, height = cyl
        else:
            raise ValueError(f"Unexpected cylinder format: {cyl}")
        xs.append(x)
        zs.append(z)

    c1, c2 = _xz_position(cam1), _xz_position(cam2)
    xs.extend([c1[0], c2[0]])
    zs.extend([c1[1], c2[1]])

    for i, cyl in enumerate(cylinders):
        if len(cyl) == 5:
            x, y, z, radius, height = cyl
        else:
            x, z, radius, height = cyl
        ax.add_patch(plt.Circle((x, z), radius, fill=False, color=colors[i]))
        ax.text(x, z, str(i), ha="center", va="center")

    draw_camera(ax, cam1, "red", label="Cam1")
    draw_camera(ax, cam2, "blue", label="Cam2")
    draw_fov_cone(ax, cam1, np.tan(cam1.fov / 2), color="red")
    draw_fov_cone(ax, cam2, np.tan(cam2.fov / 2), color="blue")
    ax.set_aspect("equal")
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(zs) - pad, max(zs) + pad)
    ax.set_xlabel("Global X")
    ax.set_ylabel("Global Z")
    ax.set_title(title)
