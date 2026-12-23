"""Generates ``tree_mesh.ply``, the example mesh.

The trunk is a bundle of strands twisted around each other. Each strand spreads into a root at the
bottom and into a limb at the top, and the limbs carry side branches. All of them are blended into
one distance field on a grid, whose zero level set becomes the mesh.

Needs scikit-image and fast-simplification: ``python data/make_tree.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes

SEED = 29
FORK_HEIGHT = 1.1
TIP_RADIUS = 0.019


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _heading(azimuth: float, elevation: float) -> np.ndarray:
    flat = np.cos(elevation)
    return np.array([flat * np.cos(azimuth), flat * np.sin(azimuth), np.sin(elevation)])


def _trunk_center(height: np.ndarray) -> np.ndarray:
    """Centre line of the trunk, a gentle S."""
    t = np.asarray(height) / FORK_HEIGHT
    return np.stack([0.13 * np.sin(2.9 * t), 0.05 * np.sin(3.5 * t), np.asarray(height)], axis=-1)


class TreeGrower:
    """Collects tapered segments with ends ``(N, 2, 3)`` and radii ``(N, 2)``."""

    def __init__(self, seed: int) -> None:
        self._random = np.random.default_rng(seed)
        self.ends: list[np.ndarray] = []
        self.radii: list[np.ndarray] = []
        self._unbranched: list[tuple[np.ndarray, np.ndarray, int]] = []

    def grow(self, n_strands: int = 7) -> None:
        """Grow the whole tree."""
        height = np.linspace(0.30, FORK_HEIGHT, 40)
        t = height / FORK_HEIGHT
        low = 1 - t
        # Steep and flat limbs alternate around the trunk.
        elevations = np.radians([28, 62, 38, 70, 24, 52, 44])
        for i in range(n_strands):
            turn = 2 * np.pi * i / n_strands + self._random.uniform(-0.2, 0.2)
            angle = turn + 3.2 * t + 0.25 * np.sin(5 * t + 2 * turn)
            spread = 0.098 + 0.02 * np.sin(4 * t + 3 * turn) + 0.10 * low**1.5
            around = np.stack([np.cos(angle), np.sin(angle), 0 * angle], axis=1)
            strand = _trunk_center(height) + spread[:, None] * around
            thick = 0.072 + 0.040 * low + self._random.uniform(-0.004, 0.014)
            self._add(strand, thick)
            self._root(strand[0], angle[0], thick[0])
            target = _heading(angle[-1] + 0.35, elevations[i % 7] + self._random.normal(0, 0.06))
            length = 1.5 + 0.35 * np.sin(elevations[i % 7]) + self._random.uniform(-0.15, 0.15)
            course = self._curve(strand[-1], strand[-1] - strand[-2], target, length)
            self._limb(course, thick[-1], level=0)
        core = np.linspace(0.2, FORK_HEIGHT, 20)
        self._add(_trunk_center(core), np.linspace(0.13, 0.09, 20))
        top = _trunk_center(FORK_HEIGHT)
        self._limb(self._curve(top, _heading(0, 1.5), _heading(2, 1.4), 1.75), 0.09, level=0)
        self._grow_side_branches()

    def _add(self, points: np.ndarray, radii: np.ndarray) -> None:
        self.ends.extend(np.stack([points[:-1], points[1:]], axis=1))
        self.radii.extend(np.stack([radii[:-1], radii[1:]], axis=1))

    def _curve(
        self, start: np.ndarray, heading: np.ndarray, target: np.ndarray, length: float
    ) -> np.ndarray:
        """A winding course that swings from ``heading`` towards ``target``."""
        n = max(5, round(length / 0.055))
        points, heading = [start], _unit(heading)
        wander = _unit(self._random.normal(size=3))
        for _ in range(n):
            wander = _unit(wander + self._random.normal(0, 0.45, 3))
            heading = _unit(heading + 0.20 * target + 0.085 * wander + [0, 0, 0.012])
            points.append(points[-1] + length / n * heading)
        return np.array(points)

    def _is_free(self, points: np.ndarray, thick: float) -> bool:
        """Whether a course keeps clear of the tree, apart from the limb it starts on."""
        ends, radii = np.array(self.ends), np.array(self.radii).max(axis=1)
        beyond = points[np.linalg.norm(points - points[0], axis=1) > 2.2 * thick + 0.07]
        gaps = np.linalg.norm(beyond[:, None] - ends.mean(axis=1), axis=2) - radii
        return bool((gaps > 0.09).all())

    def _limb(self, points: np.ndarray, thick: float, level: int) -> None:
        """Add a branch along a course, and remember it for side branches."""
        shape = np.linspace(1, 0, len(points))
        radii = TIP_RADIUS + (thick - TIP_RADIUS) * shape**0.8
        self._add(points, radii)
        self._unbranched.append((points, radii, level))

    def _grow_side_branches(self) -> None:
        """Add side branches to every limb, the thickest limbs first."""
        while self._unbranched:
            points, radii, level = self._unbranched.pop(0)
            length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            count = round(length * [2.4, 1.9][level]) if level < 2 else 0
            for fraction in np.linspace(0.25, 0.88, count):
                i = int(fraction * (len(points) - 1))
                shorter = length * (0.66 - 0.36 * fraction) * self._random.uniform(0.8, 1.2)
                thinner = max(0.70 * radii[i], 1.1 * TIP_RADIUS)
                for _ in range(12):
                    direction = self._sideways(points[i + 1] - points[i])
                    course = self._curve(points[i], direction, direction, max(shorter, 0.16))
                    if self._is_free(course, radii[i]):
                        self._limb(course, thinner, level + 1)
                        break

    def _sideways(self, along: np.ndarray) -> np.ndarray:
        """A random direction that leaves a limb at a narrow angle, rather upward than down."""
        along = _unit(along)
        away = self._random.normal(size=3)
        away = _unit(away - (away @ along) * along)
        angle = self._random.uniform(0.6, 0.95)
        return _unit(np.cos(angle) * along + np.sin(angle) * away + [0, 0, 0.15])

    def _root(self, start: np.ndarray, outward: float, thick: float) -> None:
        """Add a root that arches down from the trunk and then winds along the ground."""
        n, length = 32, self._random.uniform(0.65, 1.05)
        bend = self._random.normal(0, 0.03)
        azimuths = outward + np.cumsum(self._random.normal(bend, 0.09, n))
        steps = length / n * np.stack([np.cos(azimuths), np.sin(azimuths)], axis=1)
        along = np.linspace(0, length, n + 1)
        course = np.zeros((n + 1, 3))
        course[1:, :2] = np.cumsum(steps, axis=0)
        ripple = 0.025 * np.sin(9 * along + self._random.uniform(0, 6)) * (along / 0.3).clip(0, 1)
        course[:, 2] = -(start[2] - 0.02) * (1 - np.exp(-((along / 0.24) ** 1.3))) + ripple
        self._add(start + course, thick * np.linspace(1, 0.17, n + 1) ** 0.85)


def blend(ends: np.ndarray, radii: np.ndarray, spacing: float) -> trimesh.Trimesh:
    """Mesh of the union of all segments, with rounded creases between them."""
    origin = ends.min(axis=(0, 1)) - 0.3
    shape = np.ceil((ends.max(axis=(0, 1)) + 0.3 - origin) / spacing).astype(int)
    grid = np.full(shape, 1.0, dtype=np.float32)
    for (start, end), (first, last) in zip(ends, radii):
        smooth = 0.25 * min(first, last)
        reach = max(first, last) + smooth + 3 * spacing
        low = ((np.minimum(start, end) - reach - origin) / spacing).astype(int).clip(0)
        high = np.ceil((np.maximum(start, end) + reach - origin) / spacing).astype(int)
        box = tuple(slice(a, b) for a, b in zip(low, np.minimum(high, shape)))
        axes = [origin[i] + spacing * np.arange(box[i].start, box[i].stop) for i in range(3)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        along = end - start
        t = ((points - start) @ along / (along @ along)).clip(0, 1)
        distance = np.linalg.norm(points - start - t[..., None] * along, axis=-1)
        distance -= first + t * (last - first)
        overlap = (smooth - np.abs(grid[box] - distance)).clip(0) / smooth
        grid[box] = np.minimum(grid[box], distance) - overlap**2 * smooth / 4
    vertices, faces, _, _ = marching_cubes(grid, 0.0, spacing=(spacing,) * 3)
    mesh = trimesh.Trimesh(vertices + origin, faces)
    return trimesh.smoothing.filter_taubin(mesh, iterations=10)


def make_tree(seed: int = SEED, spacing: float = 0.01, n_faces: int = 14_000) -> trimesh.Trimesh:
    """Generate the mesh, with z pointing up."""
    tree = TreeGrower(seed)
    tree.grow()
    mesh = blend(np.array(tree.ends), np.array(tree.radii), spacing)
    mesh = max(mesh.split(), key=lambda part: part.volume)
    return mesh.simplify_quadric_decimation(face_count=n_faces, aggression=5)


if __name__ == "__main__":
    make_tree().export(Path(__file__).with_name("tree_mesh.ply"))
