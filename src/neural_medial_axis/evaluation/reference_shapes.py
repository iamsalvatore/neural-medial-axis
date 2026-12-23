"""Shapes whose medial axis is known in closed form, used to verify the extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import trimesh


class ReferenceShape(ABC):
    """A solid with a known medial axis, centred at the origin.

    ``max_radius`` is its largest inscribed radius and ``section`` the plane, as the index of its
    normal and its coordinate, that shows the axis best.
    """

    name: str
    max_radius: float
    section: tuple[int, float] = (1, 0.0)

    @abstractmethod
    def mesh(self) -> trimesh.Trimesh:
        """Triangle mesh of the surface."""

    @abstractmethod
    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """Exact signed distance, negative inside."""

    @abstractmethod
    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        """Distance from interior points to the medial axis."""

    @abstractmethod
    def axis_samples(self, count: int) -> np.ndarray:
        """Points on the part of the axis whose two contacts face each other."""


class Sphere(ReferenceShape):
    """Ball; the axis is its centre."""

    name = "sphere"

    def __init__(self, radius: float = 0.5) -> None:
        self.max_radius = radius

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.creation.icosphere(subdivisions=5, radius=self.max_radius)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return self.distance_to_axis(points) - self.max_radius

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(points, axis=1)

    def axis_samples(self, count: int) -> np.ndarray:
        return np.zeros((1, 3))


class Capsule(ReferenceShape):
    """Cylinder with round ends; the axis is a segment along z."""

    name = "capsule"

    def __init__(self, half_length: float = 0.6, radius: float = 0.25) -> None:
        self.half_length = half_length
        self.max_radius = radius

    def mesh(self) -> trimesh.Trimesh:
        mesh = trimesh.creation.capsule(2 * self.half_length, self.max_radius, count=[64, 64])
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        return mesh

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return self.distance_to_axis(points) - self.max_radius

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        nearest = np.zeros_like(points)
        nearest[:, 2] = np.clip(points[:, 2], -self.half_length, self.half_length)
        return np.linalg.norm(points - nearest, axis=1)

    def axis_samples(self, count: int) -> np.ndarray:
        z = np.linspace(-self.half_length, self.half_length, count)
        return np.column_stack([0 * z, 0 * z, z])


class Torus(ReferenceShape):
    """Ring around z; the axis is a closed circle."""

    name = "torus"
    section = (2, 0.0)

    def __init__(self, ring_radius: float = 0.7, tube_radius: float = 0.2) -> None:
        self.ring_radius = ring_radius
        self.max_radius = tube_radius

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.creation.torus(
            self.ring_radius, self.max_radius, major_sections=128, minor_sections=64
        )

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        return self.distance_to_axis(points) - self.max_radius

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        return np.hypot(np.hypot(points[:, 0], points[:, 1]) - self.ring_radius, points[:, 2])

    def axis_samples(self, count: int) -> np.ndarray:
        angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
        ring = self.ring_radius
        return np.column_stack([ring * np.cos(angle), ring * np.sin(angle), 0 * angle])


class Slab(ReferenceShape):
    """Flat box; the axis is a sheet halfway up, joined to the edges by bisector planes."""

    name = "slab"

    def __init__(self, half_sizes: tuple[float, float, float] = (0.8, 0.6, 0.2)) -> None:
        self.half_sizes = np.array(half_sizes)
        self.max_radius = float(self.half_sizes.min())

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.creation.box(2 * self.half_sizes)

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        excess = np.abs(points) - self.half_sizes
        outside = np.linalg.norm(np.maximum(excess, 0), axis=1)
        return outside + np.minimum(excess.max(axis=1), 0)

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        # The axis bounds the region closest to each face, so the nearest bisector plane counts:
        # the opposite face bisects at half the difference in depth, the others at 1 / sqrt(2).
        depths = np.concatenate([self.half_sizes - points, self.half_sizes + points], axis=1)
        nearest = depths.argmin(axis=1)
        rows = np.arange(len(points))
        to_bisector = (depths - depths[rows, nearest][:, None]) / np.sqrt(2)
        to_bisector[rows, (nearest + 3) % 6] /= np.sqrt(2)
        to_bisector[rows, nearest] = np.inf
        return to_bisector.min(axis=1)

    def axis_samples(self, count: int) -> np.ndarray:
        side = int(np.ceil(np.sqrt(count)))
        x_limit, y_limit = self.half_sizes[:2] - self.half_sizes[2]
        x, y = np.meshgrid(
            np.linspace(-x_limit, x_limit, side), np.linspace(-y_limit, y_limit, side)
        )
        return np.column_stack([x.ravel(), y.ravel(), 0 * x.ravel()])


REFERENCE_SHAPES: tuple[type[ReferenceShape], ...] = (Sphere, Capsule, Torus, Slab)
