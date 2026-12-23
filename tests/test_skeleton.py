"""The skeleton builder on hand-made axis points inside simple solids."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from torch import nn

from neural_medial_axis import AxisPoints, NeuralSDF, SkeletonBuilder
from neural_medial_axis.core.skeleton import _nearest_in_other_piece

RADIUS = 0.1


class Tubes(nn.Module):
    """Exact distance to a union of round tubes given by their centre lines."""

    def __init__(self, *segments) -> None:
        super().__init__()
        self.register_buffer("segments", torch.tensor(segments, dtype=torch.float32))

    def forward(self, x):
        start, end = self.segments[:, 0], self.segments[:, 1]
        along = end - start
        offset = x[:, None] - start
        t = ((offset * along).sum(-1) / (along * along).sum(-1)).clamp(0, 1)
        return (offset - t[..., None] * along).norm(dim=-1).min(dim=1).values - RADIUS


def _skeleton(*segments, gap: tuple[float, float] | None = None):
    lines = [np.linspace(start, end, 500) for start, end in segments]
    positions = np.vstack(lines)
    if gap:
        positions = positions[(positions[:, 0] < gap[0]) | (positions[:, 0] > gap[1])]
    positions = torch.as_tensor(positions, dtype=torch.float32)
    radii = torch.full((len(positions),), RADIUS)
    index = torch.arange(len(positions))
    points = AxisPoints(positions, radii, radii, positions, positions, index)
    return SkeletonBuilder(NeuralSDF(Tubes(*segments))).build(points)


def test_tube_gives_one_curve():
    skeleton = _skeleton(((0, 0, 0), (1, 0, 0)))
    assert skeleton.n_components == 1
    assert (skeleton.degrees == 1).sum() == 2 and skeleton.degrees.max() == 2
    np.testing.assert_allclose(skeleton.radii, RADIUS, atol=1e-6)


def test_bends_do_not_shrink():
    angle = np.linspace(0, 1.5 * np.pi, 41)
    arc = np.column_stack([np.cos(angle), np.sin(angle), 0 * angle])
    skeleton = _skeleton(*zip(arc[:-1].tolist(), arc[1:].tolist()))
    assert skeleton.n_components == 1
    off_centre = np.abs(np.linalg.norm(skeleton.nodes, axis=1) - 1)
    assert off_centre.max() < 0.05 * RADIUS


def test_fork_gives_three_tips_and_one_junction():
    centre = (0, 0, 0)
    skeleton = _skeleton((centre, (1, 0, 0)), (centre, (-1, 1, 0)), (centre, (-1, -1, 0)))
    assert skeleton.n_components == 1
    assert (skeleton.degrees == 1).sum() == 3
    assert (skeleton.degrees > 2).sum() == 1


def test_missing_flips_are_bridged_inside_the_solid():
    assert _skeleton(((0, 0, 0), (1, 0, 0)), gap=(0.3, 0.7)).n_components == 1


def test_separate_solids_are_not_joined():
    skeleton = _skeleton(((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)))
    assert skeleton.n_components == 2


def test_no_points_are_rejected():
    empty = torch.empty(0, 3)
    points = AxisPoints(empty, empty[:, 0], empty[:, 0], empty, empty, torch.empty(0).long())
    with pytest.raises(ValueError, match="no axis points"):
        SkeletonBuilder(NeuralSDF(Tubes(((0, 0, 0), (1, 0, 0))))).build(points)


def test_ply_holds_every_node_and_edge(tmp_path):
    skeleton = _skeleton(((0, 0, 0), (1, 0, 0)))
    skeleton.save_ply(tmp_path / "skeleton.ply")
    header, body = (tmp_path / "skeleton.ply").read_bytes().split(b"end_header\n", 1)
    assert f"element vertex {len(skeleton.nodes)}".encode() in header
    edges = np.frombuffer(body[19 * len(skeleton.nodes) :], dtype="<i4").reshape(-1, 2)
    np.testing.assert_array_equal(edges, skeleton.edges)


def test_nearest_in_other_piece_matches_brute_force():
    generator = np.random.default_rng(0)
    points, label = generator.normal(size=(300, 3)), generator.integers(0, 4, 300)
    label[:200] = 0
    queries = np.flatnonzero(label != 1)
    distance, nearest = _nearest_in_other_piece(cKDTree(points), label, queries)
    apart = np.linalg.norm(points[queries, None] - points, axis=2)
    apart[label[queries][:, None] == label] = np.inf
    np.testing.assert_array_equal(nearest, apart.argmin(axis=1))
    np.testing.assert_allclose(distance, apart.min(axis=1))
