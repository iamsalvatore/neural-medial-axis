"""Exact signed distance to a triangle mesh, used to train and to check the neural SDF.

Real meshes are rarely one clean closed surface; a tree, for example, is often modelled as many
tubes pushed into each other. Three rules make the distance well defined:

1. open boundaries are closed with caps,
2. a point is inside if the closed surface wraps around it, which handles overlapping parts,
3. walls buried inside another part are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .device import default_device
from .triangle_groups import TriangleGroups
from .triangles import TINY, closest_points, normals_and_areas, split_in_four

_SPLIT_LEVELS = 4


@dataclass(frozen=True)
class SurfacePoints:
    """Points on the surface with their outward unit normals, both ``(N, 3)``."""

    positions: torch.Tensor
    normals: torch.Tensor


class MeshDistance:
    """Exact signed distance to the solid bounded by a triangle mesh.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Surface with consistently oriented faces. It may be open and may intersect itself.
    device : str or torch.device, optional
        Where queries are computed; the GPU if there is one.
    """

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        device: str | torch.device | None = None,
    ) -> None:
        if len(mesh.faces) == 0:
            raise ValueError("the mesh has no faces")
        self.device = torch.device(device or default_device())
        closed = close_boundaries(mesh)
        self.bounds = np.asarray(closed.bounds, dtype=np.float64)
        self._diagonal = float(np.linalg.norm(closed.extents))
        solid = torch.tensor(np.array(closed.triangles), dtype=torch.float32, device=self.device)
        self._solid_groups = TriangleGroups(solid)
        self._surface = self._outer_triangles(solid)
        if len(self._surface) == 0:
            raise ValueError("the mesh encloses no volume")
        self._normals, self._areas = normals_and_areas(self._surface)
        self._surface_groups = TriangleGroups(self._surface)

    def contains(self, points: torch.Tensor) -> torch.Tensor:
        """True for points inside the solid."""
        return self._solid_groups.winding_numbers(points) > 0.5

    def value(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance ``(N,)``, negative inside."""
        return self.value_and_gradient(points)[0]

    def value_and_gradient(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed distance ``(N,)``, negative inside, and its unit gradient ``(N, 3)``."""
        nearest = self._surface_groups.nearest(points)
        offset = points - closest_points(points, self._surface[nearest])
        distance = offset.norm(dim=-1)
        sign = torch.where(self.contains(points), -1.0, 1.0)
        direction = sign[:, None] * offset / distance.clamp(min=TINY)[:, None]
        # On the surface the offset vanishes, and the face normal is the gradient.
        on_surface = distance < 1e-6 * self._diagonal
        gradient = torch.where(on_surface[:, None], self._normals[nearest], direction)
        return sign * distance, gradient

    def sample_surface(self, count: int, generator: torch.Generator) -> SurfacePoints:
        """Draw points uniformly by area, with a generator on the processor."""
        # Sums over many faces need 64-bit numbers, which Apple GPUs do not have.
        cumulative = self._areas.cpu().double().cumsum(0)
        draws = torch.rand(count, generator=generator, dtype=torch.float64)
        faces = torch.searchsorted(cumulative, draws * cumulative[-1])
        faces = faces.clamp(max=len(cumulative) - 1).to(self.device)
        u, v = torch.rand(2, count, 1, generator=generator).to(self.device)
        root = u.sqrt()
        a, b, c = self._surface[faces].unbind(dim=1)
        positions = (1 - root) * a + root * (1 - v) * b + root * v * c
        return SurfacePoints(positions, self._normals[faces])

    def _outer_triangles(self, solid: torch.Tensor) -> torch.Tensor:
        """Triangles that separate inside from outside, split where they are partly buried."""
        outer, pending = [], solid
        for level in range(_SPLIT_LEVELS + 1):
            normals, areas = normals_and_areas(pending)
            pending, normals = pending[areas > TINY], normals[areas > TINY]
            if len(pending) == 0:
                break
            is_outer = self._probe(pending, normals)
            whole = is_outer.all(dim=1)
            mixed = is_outer.any(dim=1) & ~whole
            outer.append(pending[whole])
            if level == _SPLIT_LEVELS:
                outer.append(pending[mixed & is_outer[:, -1]])
            pending = split_in_four(pending[mixed])
        return torch.cat(outer) if outer else solid[:0]

    def _probe(self, triangles: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        """Whether a triangle is on the outside near each corner and, last, at its centre."""
        center = triangles.mean(dim=1, keepdim=True)
        probes = torch.cat([center + 0.9 * (triangles - center), center], dim=1)
        shift = 1e-4 * self._diagonal * normals[:, None]
        outside = ~self.contains((probes + shift).reshape(-1, 3))
        inside = self.contains((probes - shift).reshape(-1, 3))
        return (outside & inside).reshape(-1, 4)


def close_boundaries(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy in which each open boundary loop is capped with a fan of triangles.

    Connected components that enclose a negative volume are flipped to face outward.
    """
    closed = mesh.copy()
    closed.merge_vertices(merge_tex=True, merge_norm=True)
    edges = closed.edges
    _, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    boundary = edges[first[counts == 1]]
    if len(boundary):
        n = len(closed.vertices)
        links = coo_matrix((np.ones(len(boundary)), boundary.T), shape=(n, n))
        _, component = connected_components(links, directed=False)
        _, loop = np.unique(component[boundary[:, 0]], return_inverse=True)
        centers = np.stack(
            [
                closed.vertices[np.unique(boundary[loop == i])].mean(axis=0)
                for i in range(loop.max() + 1)
            ]
        )
        caps = np.column_stack([boundary[:, 1], boundary[:, 0], n + loop])
        closed = trimesh.Trimesh(
            np.vstack([closed.vertices, centers]), np.vstack([closed.faces, caps]), process=False
        )
    parts = closed.split(only_watertight=False)
    for part in parts:
        if part.volume < 0:
            part.invert()
    return trimesh.util.concatenate(parts)
