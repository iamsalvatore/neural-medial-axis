"""Triangles in compact groups, so that a query only measures the few groups close to it."""

from __future__ import annotations

import math

import torch

from .triangles import closest_points, dot, normals_and_areas, winding_numbers

_GROUP_SIZE = 24
_FIRST_GROUPS = 2
# From this many group radii on, a group counts as one flat piece in the winding number.
_FAR = 3.0


class TriangleGroups:
    """Nearest-triangle and winding-number queries on ``(F, 3, 3)`` triangles.

    The triangles are halved along their longest side until the groups are small. Every group lies
    in a ball and between two planes. The nearest triangle is exact, because a group is only
    skipped if one of these is farther away than a triangle already found. In the winding number, distant groups are replaced
    by one flat piece with the same area vector (Barill et al., 2018).
    """

    def __init__(self, triangles: torch.Tensor, pairs_per_batch: int = 20_000_000) -> None:
        self._triangles = triangles
        self._pairs_per_batch = pairs_per_batch
        self._members, self._is_first_copy = _halve(triangles.mean(dim=1))
        self._corners = triangles[self._members]
        normals, areas = normals_and_areas(self._corners)
        areas = areas * self._is_first_copy
        self._area_vectors = (normals * areas[..., None]).sum(dim=1)
        corners = self._corners.flatten(1, 2)
        self._centers = (corners.amin(dim=1) + corners.amax(dim=1)) / 2
        self._radii = (corners - self._centers[:, None]).norm(dim=-1).amax(dim=1)
        # The group also lies between two planes, which are close together where it is flat.
        self._normals = torch.nn.functional.normalize(self._area_vectors, dim=-1)
        heights = (corners * self._normals[:, None]).sum(dim=-1)
        self._middles = (heights.amin(dim=1) + heights.amax(dim=1)) / 2
        self._half_heights = (heights.amax(dim=1) - heights.amin(dim=1)) / 2

    def nearest(self, points: torch.Tensor) -> torch.Tensor:
        """Index of the closest triangle to each of ``(P, 3)`` points."""
        return torch.cat([self._nearest(batch) for batch in self._batches(points)])

    def winding_numbers(self, points: torch.Tensor) -> torch.Tensor:
        """How often the triangles wrap around each of ``(P, 3)`` points."""
        return torch.cat([self._winding_numbers(batch) for batch in self._batches(points)])

    def _nearest(self, points: torch.Tensor) -> torch.Tensor:
        to_ball = self._distances_to_centers(points) - self._radii
        to_planes = (points @ self._normals.T - self._middles).abs() - self._half_heights
        bounds = torch.maximum(to_ball, to_planes)
        first = bounds.topk(min(_FIRST_GROUPS, len(self._radii)), dim=1, largest=False).indices
        rows = torch.arange(len(points), device=points.device)
        best, nearest = self._closest_member(points, rows.repeat_interleave(first.shape[1]), first)

        open_ = bounds < best[:, None] * (1 + 1e-5) + 1e-7
        open_.scatter_(1, first, False)
        rows, groups = open_.nonzero(as_tuple=True)
        for some_rows, some_groups in zip(self._split(rows), self._split(groups)):
            distance, member = self._measure(points[some_rows], some_groups)
            best.scatter_reduce_(0, some_rows, distance, "amin")
            wins = distance == best[some_rows]
            nearest[some_rows[wins]] = member[wins]
        return nearest

    def _closest_member(
        self, points: torch.Tensor, rows: torch.Tensor, groups: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance and index of the closest triangle in the ``(P, G)`` groups of each point."""
        parts = zip(self._split(rows), self._split(groups.flatten()))
        measured = [self._measure(points[some], group) for some, group in parts]
        distances, members = (torch.cat(part).view(groups.shape) for part in zip(*measured))
        best, choice = distances.min(dim=1)
        return best, members.gather(1, choice[:, None]).squeeze(1)

    def _measure(
        self, points: torch.Tensor, groups: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance and index of the closest triangle in the matching group of each point."""
        points = points[:, None]
        distances = (points - closest_points(points, self._corners[groups])).norm(dim=-1)
        best, choice = distances.min(dim=1)
        return best, self._members[groups, choice]

    def _winding_numbers(self, points: torch.Tensor) -> torch.Tensor:
        distances = self._distances_to_centers(points)
        is_far = distances > _FAR * self._radii
        # The solid angle of a small flat piece is its area vector times offset / distance^3.
        flux = (self._area_vectors * self._centers).sum(dim=-1) - points @ self._area_vectors.T
        total = torch.where(is_far, flux / distances**3, 0.0).sum(dim=1) / (4 * math.pi)
        rows, groups = (~is_far).nonzero(as_tuple=True)
        for some_rows, some_groups in zip(self._split(rows), self._split(groups)):
            exact = winding_numbers(
                points[some_rows], self._corners[some_groups], self._is_first_copy[some_groups]
            )
            total.index_add_(0, some_rows, exact)
        return total

    def _distances_to_centers(self, points: torch.Tensor) -> torch.Tensor:
        # Written out because torch.cdist is either inexact or many times slower here.
        squared = sum((points[:, i, None] - self._centers[:, i]).square() for i in range(3))
        return squared.sqrt()

    def _batches(self, points: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return points.split(max(1, self._pairs_per_batch // len(self._radii)))

    def _split(self, pairs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Cut a list of point-group pairs so that each part fits into memory."""
        return pairs.split(max(1, self._pairs_per_batch // (8 * self._members.shape[1])))


def _halve(centers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Members ``(G, S)`` of equally large groups, and which of them are not repeated.

    Equal sizes allow batched queries. A few triangles are repeated to fill the last places.
    """
    count = len(centers)
    n_groups = 2 ** max(0, math.ceil(math.log2(count / _GROUP_SIZE)))
    size = math.ceil(count / n_groups)
    places = torch.arange(n_groups * size, device=centers.device)[None]
    while len(places) < n_groups:
        positions = centers[places % count]
        axis = (positions.amax(dim=1) - positions.amin(dim=1)).argmax(dim=1)
        along = positions.gather(2, axis[:, None, None].expand(-1, positions.shape[1], 1))
        order = along.squeeze(2).argsort(dim=1)
        places = places.gather(1, order).reshape(2 * len(places), -1)
    return places % count, places < count
