"""Batched triangle geometry.

Triangles have shape ``(..., 3, 3)``: the last axis holds coordinates, the one before it corners.
"""

from __future__ import annotations

import math

import torch

TINY = 1e-20


def dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Inner product over the last axis."""
    return (a * b).sum(dim=-1)


def normals_and_areas(triangles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unit normals and areas."""
    a, b, c = triangles.unbind(dim=-2)
    cross = torch.linalg.cross(b - a, c - a)
    length = cross.norm(dim=-1)
    return cross / length.clamp(min=TINY)[..., None], 0.5 * length


def split_in_four(triangles: torch.Tensor) -> torch.Tensor:
    """Split each of ``(F, 3, 3)`` triangles at its edge midpoints."""
    a, b, c = triangles.unbind(dim=1)
    ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
    parts = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
    return torch.cat([torch.stack(part, dim=1) for part in parts])


def winding_numbers(
    points: torch.Tensor, triangles: torch.Tensor, weights: torch.Tensor | float = 1.0
) -> torch.Tensor:
    """How often triangles wrap around each of ``(P, 3)`` points.

    The triangles are ``(F, 3, 3)``, or ``(P, F, 3, 3)`` if every point has its own. Sums their
    signed solid angles (van Oosterom and Strackee, 1983), times the weights.
    """
    a, b, c = (corner - points[:, None] for corner in triangles.unbind(dim=-2))
    la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
    volume = dot(a, torch.linalg.cross(b, c))
    scale = la * lb * lc + dot(a, b) * lc + dot(b, c) * la + dot(c, a) * lb
    return (weights * torch.atan2(volume, scale)).sum(dim=1) / (2 * math.pi)


def closest_points(points: torch.Tensor, triangles: torch.Tensor) -> torch.Tensor:
    """Closest point on each triangle to the matching point; leading axes broadcast."""
    corners = triangles.unbind(dim=-2)
    normal = torch.linalg.cross(corners[1] - corners[0], corners[2] - corners[0])
    height = dot(points - corners[0], normal) / dot(normal, normal).clamp(min=TINY)
    over_face = torch.ones_like(height, dtype=torch.bool)
    on_edges = []
    for start, end in zip(corners, corners[1:] + corners[:1]):
        edge, offset = end - start, points - start
        over_face &= dot(torch.linalg.cross(normal, edge), offset) >= 0
        t = (dot(offset, edge) / dot(edge, edge).clamp(min=TINY)).clamp(0, 1)
        on_edges.append(start + t[..., None] * edge)
    candidates = torch.stack(on_edges, dim=-2)
    nearest = (points[..., None, :] - candidates).square().sum(dim=-1).argmin(dim=-1)
    index = nearest[..., None, None].expand(*nearest.shape, 1, 3)
    on_edge = candidates.gather(-2, index).squeeze(-2)
    return torch.where(over_face[..., None], points - height[..., None] * normal, on_edge)
