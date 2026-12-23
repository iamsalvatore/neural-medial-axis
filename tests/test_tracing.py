"""The tracer on exact fields, where every error is the tracer's own."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from neural_medial_axis import MeshDistance, SignFlipTracer
from neural_medial_axis.evaluation.reference_shapes import REFERENCE_SHAPES


class HalfSpace:
    """Solid without an opposite wall: a ray that enters never comes out, so q never flips."""

    def value_and_gradient(self, points):
        return points[:, 2], torch.tensor([0.0, 0.0, 1.0], device=points.device).expand(
            len(points), 3
        )


class Ball:
    def value_and_gradient(self, points):
        distance = points.norm(dim=-1)
        return distance - 0.5, points / distance.clamp(min=1e-12)[:, None]


@pytest.mark.parametrize("shape_type", REFERENCE_SHAPES)
def test_flips_lie_on_the_known_axis(shape_type, device, generator):
    shape = shape_type()
    distance = MeshDistance(shape.mesh(), device)
    surface = distance.sample_surface(1000, generator)
    flips = SignFlipTracer(distance).trace(surface.positions, -surface.normals)
    assert len(flips) == 1000
    points = flips.touching_seed(relative=0.05, absolute=0.0)
    assert len(points) > 200
    positions = points.positions.cpu().numpy().astype(np.float64)
    assert np.percentile(shape.distance_to_axis(positions), 95) < 0.05 * shape.max_radius
    np.testing.assert_allclose(
        points.radii.cpu().numpy(), -shape.signed_distance(positions), atol=2e-3
    )


def test_ball_flips_at_its_centre(device):
    direction = torch.nn.functional.normalize(torch.randn(100, 3, device=device), dim=-1)
    flips = SignFlipTracer(Ball()).trace(0.5 * direction, -direction)
    assert flips.positions.norm(dim=-1).max() < 1e-4
    assert flips.contact_errors.max() < 1e-4


def test_seeds_are_projected_to_the_surface(device):
    points = 0.45 * torch.nn.functional.normalize(torch.randn(100, 3, device=device), dim=-1)
    flips = SignFlipTracer(Ball()).trace_from(points)
    torch.testing.assert_close(flips.seeds.norm(dim=-1), torch.full((100,), 0.5, device=device))


def test_rays_without_a_flip_are_left_out(device):
    seeds = torch.zeros(5, 3, device=device)
    directions = torch.tensor([0.0, 0.0, -1.0], device=device).expand(5, 3)
    assert len(SignFlipTracer(HalfSpace()).trace(seeds, directions)) == 0


def test_ply_is_readable_and_keeps_the_radii(device, tmp_path):
    direction = torch.nn.functional.normalize(torch.randn(100, 3, device=device), dim=-1)
    flips = SignFlipTracer(Ball()).trace(0.5 * direction, -direction)
    flips.save_ply(tmp_path / "axis.ply")
    loaded = trimesh.load(tmp_path / "axis.ply")
    np.testing.assert_allclose(loaded.vertices, flips.positions.cpu().numpy(), atol=1e-6)
    body = (tmp_path / "axis.ply").read_bytes().split(b"end_header\n", 1)[1]
    radii = np.frombuffer(body, dtype=[("p", "<f4", 3), ("r", "<f4"), ("c", "u1", 3)])["r"]
    np.testing.assert_allclose(radii, flips.radii.cpu().numpy())
