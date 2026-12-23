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
from .triangles import TINY, closest_points, normals_and_areas, split_in_four, winding_numbers

_CANDIDATES = 96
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
    pairs_per_batch : int
        Upper bound on the point-triangle pairs held in memory at once.
    """

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        device: str | torch.device | None = None,
        pairs_per_batch: int = 20_000_000,
    ) -> None:
        if len(mesh.faces) == 0:
            raise ValueError("the mesh has no faces")
        self.device = torch.device(device or default_device())
        self._pairs_per_batch = pairs_per_batch
        closed = close_boundaries(mesh)
        self.bounds = np.asarray(closed.bounds, dtype=np.float64)
        self._diagonal = float(np.linalg.norm(closed.extents))
        self._solid = torch.tensor(
            np.array(closed.triangles), dtype=torch.float32, device=self.device
        )
        self._surface = self._outer_triangles()
        if len(self._surface) == 0:
            raise ValueError("the mesh encloses no volume")
        self._normals, self._areas = normals_and_areas(self._surface)
        self._centers = self._surface.mean(dim=1)
        self._reaches = (self._surface - self._centers[:, None]).norm(dim=-1).amax(dim=1)

    def contains(self, points: torch.Tensor) -> torch.Tensor:
        """True for points inside the solid."""
        batches = points.split(self._batch_size(len(self._solid)))
        return torch.cat([winding_numbers(batch, self._solid) > 0.5 for batch in batches])

    def value(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance ``(N,)``, negative inside."""
        return self.value_and_gradient(points)[0]

    def value_and_gradient(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Signed distance ``(N,)``, negative inside, and its unit gradient ``(N, 3)``."""
        batches = points.split(self._batch_size(len(self._surface)))
        nearest = torch.cat([self._nearest_triangles(batch) for batch in batches])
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

    def _nearest_triangles(self, points: torch.Tensor) -> torch.Tensor:
        """Index of the closest triangle to each point.

        A triangle is never closer than its centre minus its reach. Only the most promising
        triangles by that bound are measured; the few points where the bound cannot rule out the
        rest are compared with every triangle.
        """
        count = min(_CANDIDATES, len(self._surface) - 1)
        if count < 1:
            return torch.zeros(len(points), dtype=torch.long, device=points.device)
        # Written out because torch.cdist is either inexact or many times slower here.
        squared = sum((points[:, i, None] - self._centers[:, i]).square() for i in range(3))
        bounds, candidates = (squared.sqrt() - self._reaches).topk(count + 1, dim=1, largest=False)
        distances = self._distances(points, self._surface[candidates[:, :count]])
        best, choice = distances.min(dim=1)
        nearest = candidates.gather(1, choice[:, None]).squeeze(1)
        unsure = (best > bounds[:, count] - 1e-6 * self._diagonal).nonzero().squeeze(1)
        for index in unsure.split(max(1, self._batch_size(len(self._surface)) // 8)):
            nearest[index] = self._distances(points[index], self._surface[None]).argmin(dim=1)
        return nearest

    @staticmethod
    def _distances(points: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
        points = points[:, None]
        return (points - closest_points(points, triangles)).norm(dim=-1)

    def _outer_triangles(self) -> torch.Tensor:
        """Triangles that separate inside from outside, split where they are partly buried."""
        outer, pending = [], self._solid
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
        return torch.cat(outer) if outer else self._solid[:0]

    def _probe(self, triangles: torch.Tensor, normals: torch.Tensor) -> torch.Tensor:
        """Whether a triangle is on the outside near each corner and, last, at its centre."""
        center = triangles.mean(dim=1, keepdim=True)
        probes = torch.cat([center + 0.9 * (triangles - center), center], dim=1)
        shift = 1e-4 * self._diagonal * normals[:, None]
        outside = ~self.contains((probes + shift).reshape(-1, 3))
        inside = self.contains((probes - shift).reshape(-1, 3))
        return (outside & inside).reshape(-1, 4)

    def _batch_size(self, n_triangles: int) -> int:
        return max(1, self._pairs_per_batch // n_triangles)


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
