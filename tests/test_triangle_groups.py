"""Grouping the triangles must not change what is measured."""

from __future__ import annotations

import pytest
import torch
import trimesh

from neural_medial_axis.core.triangle_groups import TriangleGroups
from neural_medial_axis.core.triangles import closest_points, normals_and_areas, winding_numbers


@pytest.fixture(params=["torus", "one long triangle", "three triangles"])
def triangles(request, device) -> torch.Tensor:
    mesh = trimesh.creation.torus(0.6, 0.2, major_sections=40, minor_sections=20)
    corners = torch.tensor(mesh.triangles.copy(), dtype=torch.float32, device=device)
    if request.param == "three triangles":
        return corners[:3]
    if request.param == "one long triangle":
        long = torch.tensor([[[-3.0, 0, 0.5], [3, 0, 0.5], [3, 0.1, 0.5]]], device=device)
        return torch.cat([corners, long])
    return corners


@pytest.fixture()
def points(triangles, generator) -> torch.Tensor:
    """Points in the bounding box, and points just off the surface."""
    in_box = 2 * torch.rand(500, 3, generator=generator).to(triangles.device) - 1
    normals, _ = normals_and_areas(triangles)
    return torch.cat([in_box, triangles.mean(dim=1) + 1e-3 * normals])


def _distance_to_nearest(groups, triangles, points):
    nearest = triangles[groups.nearest(points)]
    return (points - closest_points(points, nearest)).norm(dim=-1)


def test_nearest_triangle_matches_measuring_every_one(triangles, points):
    found = _distance_to_nearest(TriangleGroups(triangles), triangles, points)
    offsets = points[:, None] - closest_points(points[:, None], triangles[None])
    torch.testing.assert_close(found, offsets.norm(dim=-1).amin(dim=1), atol=1e-6, rtol=0)


def test_winding_number_is_close_to_the_exact_sum(triangles, points):
    grouped = TriangleGroups(triangles).winding_numbers(points)
    torch.testing.assert_close(grouped, winding_numbers(points, triangles), atol=0.05, rtol=0)


def test_result_does_not_depend_on_the_batch_size(triangles, points):
    whole, parts = TriangleGroups(triangles), TriangleGroups(triangles, pairs_per_batch=1000)
    # Two triangles can be equally close, so we compare the distances.
    expected = _distance_to_nearest(whole, triangles, points)
    found = _distance_to_nearest(parts, triangles, points)
    torch.testing.assert_close(found, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(whole.winding_numbers(points), parts.winding_numbers(points))
