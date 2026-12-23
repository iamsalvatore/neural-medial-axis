"""A flat cut through a solid, and rays traced from its outline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from contourpy import contour_generator
from matplotlib.axes import Axes

from ..config import TracingConfig
from ..core.neural_sdf import NeuralSDF
from ..core.tracing import AxisPoints, SignFlipTracer
from .style import BLUES, INK


@dataclass(frozen=True)
class Section:
    """Window ``center + x * right + y * up``, ``|x| <= half_width``, ``|y| <= half_height``."""

    center: np.ndarray
    right: np.ndarray
    up: np.ndarray
    half_width: float
    half_height: float

    @classmethod
    def across(cls, bounds: np.ndarray, normal_axis: int, coordinate: float) -> Section:
        """Section of a box ``(lower, upper)`` normal to a coordinate axis.

        The margin stays inside the region in which the network is trained.
        """
        right, up = np.delete(np.eye(3), normal_axis, axis=0)
        center = bounds.mean(axis=0)
        center[normal_axis] = coordinate
        sizes = np.ptp(bounds, axis=0)
        half_width, half_height = np.delete(sizes, normal_axis) / 2 + 0.04 * sizes.max()
        return cls(center, right, up, float(half_width), float(half_height))

    @property
    def normal(self) -> np.ndarray:
        """Unit vector perpendicular to the plane."""
        return np.cross(self.right, self.up)

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Left, right, bottom and top of the window."""
        return -self.half_width, self.half_width, -self.half_height, self.half_height

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """In-plane components of vectors ``(..., 3)``."""
        return vectors @ np.stack([self.right, self.up], axis=1)

    def locate(self, points: np.ndarray | torch.Tensor) -> np.ndarray:
        """In-plane coordinates of points ``(..., 3)``."""
        return self.project(np.asarray(torch.as_tensor(points).cpu()) - self.center)

    def lift(self, coordinates: np.ndarray) -> np.ndarray:
        """Points in space at in-plane coordinates ``(..., 2)``."""
        return self.center + coordinates @ np.stack([self.right, self.up])

    def ticks(self, resolution: int) -> tuple[np.ndarray, np.ndarray]:
        """Grid coordinates along both sides, ``resolution`` of them along the longer one."""
        left, right, bottom, top = self.extent
        spacing = 2 * max(self.half_width, self.half_height) / resolution
        columns, rows = (max(round(2 * half / spacing), 2) for half in (right, top))
        return np.linspace(left, right, columns), np.linspace(bottom, top, rows)

    def grid(self, resolution: int) -> np.ndarray:
        """Points ``(rows, columns, 3)`` covering the window."""
        return self.lift(np.stack(np.meshgrid(*self.ticks(resolution)), axis=-1))

    def distances(self, sdf: NeuralSDF, resolution: int = 400) -> np.ndarray:
        """Signed distance on the grid."""
        return _distances([self], sdf, resolution)[0]

    def trace(
        self, sdf: NeuralSDF, n_rays: int, config: TracingConfig = TracingConfig()
    ) -> AxisPoints:
        """Trace rays from evenly spaced outline points and keep those that stay in the plane.

        As in the extraction, a flip counts only if its inscribed ball touches the seed.
        """
        return trace_sections([self], sdf, n_rays, config)[0]

    def central_ray(self, rays: AxisPoints) -> int:
        """Index of the ray, among those traced upwards, that ends closest to the middle."""
        start, end = self.locate(rays.seeds), self.locate(rays.positions)
        offset = np.where(start[:, 1] < end[:, 1], np.abs(end[:, 0]), np.inf)
        return int(offset.argmin())

    def draw_inward_directions(
        self, panel: Axes, sdf: NeuralSDF, resolution: int = 25, **style: Any
    ) -> None:
        """Arrows along the inward gradient, all of the same length."""
        points = _tensor(self.grid(resolution).reshape(-1, 3), sdf)
        phi, gradient = sdf.value_and_gradient(points)
        inside = (phi < -0.05 * self.half_width).cpu().numpy()
        arrows = self.project(-gradient.cpu().numpy()[inside])
        arrows /= np.linalg.norm(arrows, axis=1, keepdims=True)
        x, y = self.locate(points)[inside].T
        scale = 1.04 * resolution
        panel.quiver(x, y, *arrows.T, pivot="mid", scale=scale, headwidth=4.5, zorder=2, **style)

    def draw(self, panel: Axes, sdf: NeuralSDF) -> None:
        """Colour the depth inside the solid and outline the surface."""
        phi = self.distances(sdf)
        panel.imshow(
            np.ma.masked_greater(phi, 0),
            extent=self.extent,
            origin="lower",
            cmap=BLUES.reversed(),
            interpolation="bilinear",
            zorder=1.5,
        )
        panel.contour(phi, levels=[0], extent=self.extent, colors=INK, linewidths=1.6)
        panel.set(aspect="equal", xlim=self.extent[:2], ylim=self.extent[2:])
        panel.set_axis_off()


def _distances(sections: Sequence[Section], sdf: NeuralSDF, resolution: int) -> list[np.ndarray]:
    """Signed distance on the grid of every section, evaluated together."""
    grids = [section.grid(resolution) for section in sections]
    values = sdf.value(_tensor(np.concatenate([grid.reshape(-1, 3) for grid in grids]), sdf))
    sizes = [grid.shape[0] * grid.shape[1] for grid in grids]
    parts = np.split(values.cpu().numpy(), np.cumsum(sizes)[:-1])
    return [part.reshape(grid.shape[:2]) for part, grid in zip(parts, grids)]


def _outlines(
    sections: Sequence[Section], sdf: NeuralSDF, resolution: int
) -> list[list[np.ndarray]]:
    """Polylines where each section meets the surface."""
    return [
        contour_generator(*section.ticks(resolution), phi).lines(0.0)
        for section, phi in zip(sections, _distances(sections, sdf, resolution))
    ]


def trace_sections(
    sections: Sequence[Section],
    sdf: NeuralSDF,
    n_rays: int,
    config: TracingConfig = TracingConfig(),
    resolution: int = 200,
) -> list[AxisPoints]:
    """Trace the rays of all sections together; see :meth:`Section.trace`."""
    seeds, normals, owners = [], [], []
    for index, (section, lines) in enumerate(zip(sections, _outlines(sections, sdf, resolution))):
        if not lines:
            continue
        spacing = sum(map(_length, lines)) / n_rays
        points = np.concatenate([_evenly_spaced(line, spacing) for line in lines])
        seeds.append(section.lift(points))
        normals.append(np.tile(section.normal, (len(points), 1)))
        owners.append(np.full(len(points), index))
    tracer = SignFlipTracer(sdf, float(sdf.scale), config)
    flips = tracer.axis_points(tracer.trace_from(_tensor(np.concatenate(seeds), sdf)))
    tilt = (flips.directions * _tensor(np.concatenate(normals), sdf)[flips.ray_index]).sum(dim=-1)
    flips = flips.select(tilt.abs() < 0.25)
    owner = np.concatenate(owners)[flips.ray_index.cpu().numpy()]
    chosen = (torch.as_tensor(np.flatnonzero(owner == i)) for i in range(len(sections)))
    return [flips.select(index.to(sdf.device)) for index in chosen]


def _length(line: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


def _evenly_spaced(line: np.ndarray, spacing: float) -> np.ndarray:
    """Points at equal distances along a polyline."""
    travelled = np.concatenate([[0], np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()])
    wanted = np.arange(spacing / 2, travelled[-1], spacing)
    return np.stack([np.interp(wanted, travelled, line[:, i]) for i in range(2)], axis=1)


def _tensor(values: np.ndarray, sdf: NeuralSDF) -> torch.Tensor:
    return torch.as_tensor(values, dtype=torch.float32, device=sdf.device)
