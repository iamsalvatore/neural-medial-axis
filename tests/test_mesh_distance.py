from __future__ import annotations

import numpy as np
import pytest
import torch
import trimesh

from neural_medial_axis.core.mesh_distance import MeshDistance, close_boundaries
from neural_medial_axis.evaluation.reference_shapes import REFERENCE_SHAPES, Slab


def _random_points(device: str, count: int = 2000) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return 2 * torch.rand(count, 3, generator=generator).to(device) - 1


@pytest.mark.parametrize("shape_type", REFERENCE_SHAPES)
def test_matches_closed_form_distance(shape_type, device):
    shape, points = shape_type(), _random_points(device)
    value, gradient = MeshDistance(shape.mesh(), device).value_and_gradient(points)
    expected = shape.signed_distance(points.cpu().numpy().astype(np.float64))
    # The curved shapes are faceted, which moves their surface by up to r (1 - cos(pi / 64)).
    np.testing.assert_allclose(value.cpu().numpy(), expected, atol=2e-3)
    torch.testing.assert_close(gradient.norm(dim=-1), torch.ones_like(value), atol=1e-4, rtol=0)


def test_gradient_is_the_derivative_of_the_distance(device):
    distance, points = MeshDistance(Slab().mesh(), device), _random_points(device)
    value, gradient = distance.value_and_gradient(points)
    ahead, _ = distance.value_and_gradient(points + 1e-3 * gradient)
    # Fails only for the few points whose step crosses the axis.
    assert ((ahead - value - 1e-3).abs() < 1e-5).float().mean() > 0.98


def test_open_cylinder_is_closed_and_has_an_inside(device):
    cylinder = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=48)
    sides = np.abs(cylinder.face_normals[:, 2]) < 0.5
    tube = trimesh.Trimesh(cylinder.vertices, cylinder.faces[sides])
    assert not tube.is_watertight
    assert close_boundaries(tube).is_watertight
    points = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.7]], device=device)
    assert MeshDistance(tube, device).contains(points).tolist() == [True, False]


def test_inverted_mesh_is_turned_outward(device):
    mesh = trimesh.creation.box((1, 1, 1))
    mesh.invert()
    assert MeshDistance(mesh, device).contains(torch.zeros(1, 3, device=device)).all()


def test_buried_walls_are_ignored(device):
    """Two overlapping boxes form one long box; the walls inside it must not count."""
    left, right = trimesh.creation.box((1, 0.4, 0.4)), trimesh.creation.box((1, 0.4, 0.4))
    right.apply_translation((0.7, 0, 0))
    distance = MeshDistance(trimesh.util.concatenate([left, right]), device)
    points = torch.tensor([[0.49, 0.0, 0.0], [0.2, 0.0, 0.0], [0.35, 0.05, 0.0]], device=device)
    value, _ = distance.value_and_gradient(points)
    torch.testing.assert_close(
        value, torch.tensor([-0.2, -0.2, -0.15], device=device), atol=1e-3, rtol=0
    )


def test_surface_samples_lie_on_the_surface(device, generator):
    distance = MeshDistance(Slab().mesh(), device)
    samples = distance.sample_surface(1000, generator)
    value, gradient = distance.value_and_gradient(samples.positions)
    assert value.abs().max() < 1e-5
    assert (gradient * samples.normals).sum(dim=-1).median() > 0.999


def test_empty_mesh_is_rejected(device):
    with pytest.raises(ValueError, match="no faces"):
        MeshDistance(trimesh.Trimesh(), device)
