"""Front view of a mesh, drawn as shaded triangles in two dimensions."""

from __future__ import annotations

import numpy as np
import trimesh
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection

from .section import Section

_LIGHT = np.array([0.4, 0.6, 0.7]) / np.linalg.norm([0.4, 0.6, 0.7])


class FrontView:
    """Parallel projection along a horizontal axis.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The mesh that every panel using this view shows.
    up : int
        Index of the vertical coordinate.
    """

    def __init__(self, mesh: trimesh.Trimesh, up: int) -> None:
        self._mesh = mesh
        self._right = np.eye(3)[0 if up != 0 else 1]
        self._up = np.eye(3)[up]
        self._towards_viewer = np.cross(self._right, self._up)
        corners = self.project(mesh.vertices)
        margin = 0.03 * np.ptp(corners, axis=0).max()
        self._lower, self._upper = corners.min(axis=0) - margin, corners.max(axis=0) + margin

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Left, right, bottom and top of the view."""
        return self._lower[0], self._upper[0], self._lower[1], self._upper[1]

    def project(self, points: np.ndarray) -> np.ndarray:
        """Image coordinates of points ``(..., 3)``."""
        return points @ np.stack([self._right, self._up], axis=1)

    def plane(self, through: np.ndarray, resolution: int) -> np.ndarray:
        """Points ``(resolution, resolution, 3)`` of the plane facing the viewer."""
        left, right, bottom, top = self.extent
        x = np.linspace(left, right, resolution)[None, :, None]
        y = np.linspace(bottom, top, resolution)[:, None, None]
        depth = (through @ self._towards_viewer) * self._towards_viewer
        return x * self._right + y * self._up + depth

    def frame(self, panel: Axes) -> None:
        """Fit a panel to the view and hide its axes."""
        left, right, bottom, top = self.extent
        panel.set(aspect="equal", xlim=(left, right), ylim=(bottom, top))
        panel.set_axis_off()

    def section(self, center: np.ndarray, half_size: float) -> Section:
        """Square cut facing the viewer."""
        return Section(center, self._right, self._up, half_size, half_size)

    def draw_mesh(
        self,
        panel: Axes,
        darkest: float = 0.35,
        brightest: float = 0.95,
        origin: np.ndarray | None = None,
    ) -> None:
        """Shade the faces towards the viewer in grey, far ones first.

        With ``origin``, image coordinates are measured from that point.
        """
        facing = self._mesh.face_normals @ self._towards_viewer
        depth = self._mesh.triangles_center @ self._towards_viewer
        visible = np.flatnonzero(facing > 0)
        order = visible[np.argsort(depth[visible])]
        axes = np.stack([self._right, self._up, self._towards_viewer], axis=1)
        light = np.clip(self._mesh.face_normals[order] @ axes @ _LIGHT, 0, 1)
        colors = np.repeat((darkest + (brightest - darkest) * light)[:, None], 3, axis=1)
        triangles = self.project(self._mesh.triangles[order])
        if origin is not None:
            triangles = triangles - self.project(origin)
        panel.add_collection(
            PolyCollection(triangles, facecolors=colors, edgecolors=colors, linewidths=0.3)
        )
