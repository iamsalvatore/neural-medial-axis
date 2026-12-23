"""End to end with a small network: mesh, neural SDF, sign flips."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from neural_medial_axis import (
    MedialAxisExtractor,
    MeshDistance,
    NeuralSDF,
    NeuralSDFTrainer,
    PipelineConfig,
    TracingConfig,
    TrainingConfig,
)
from neural_medial_axis.core.training import TrainingSampler
from neural_medial_axis.evaluation.evaluator import AxisEvaluator
from neural_medial_axis.evaluation.reference_shapes import Capsule
from neural_medial_axis.visualization.animation import ExtractionAnimation
from neural_medial_axis.visualization.branch import clearest_branch
from neural_medial_axis.visualization.ray_history import RayHistory
from neural_medial_axis.visualization.section import Section
from neural_medial_axis.visualization.tracing_animation import TracingAnimation
from neural_medial_axis.visualization.view import FrontView

QUICK = TrainingConfig(
    width=128,
    depth=4,
    steps=1500,
    batch_size=8192,
    n_surface=50_000,
    n_interior=100_000,
    n_volume=50_000,
)
CONFIG = PipelineConfig(training=QUICK, tracing=TracingConfig(n_rays=20_000))


@pytest.fixture(scope="module")
def capsule(device):
    shape = Capsule()
    distance = MeshDistance(shape.mesh(), device)
    axis = MedialAxisExtractor(CONFIG).extract(distance)
    return shape, distance, axis


def test_axis_of_a_capsule(capsule):
    shape, distance, axis = capsule
    report = AxisEvaluator(axis, distance, n_samples=2000).against_reference(shape)
    assert report.flip_rate > 0.999
    assert report.axis_error.p95 < 0.05
    assert report.completeness.max < 0.1
    assert report.radius_error.mean < 0.05
    assert report.skeleton_error.p95 < 0.05
    assert (report.skeleton.components, report.skeleton.tips) == (1, 2)


def test_neural_gradient_matches_finite_differences(capsule):
    _, distance, axis = capsule
    points = distance.sample_surface(200, torch.Generator().manual_seed(3)).positions
    _, gradient = axis.sdf.value_and_gradient(points)
    step = 1e-2 * torch.eye(3, device=points.device)
    numeric = torch.stack(
        [(axis.sdf.value(points + h) - axis.sdf.value(points - h)) / 2e-2 for h in step], dim=1
    )
    assert (gradient - numeric).norm(dim=-1).median() < 0.02


def test_same_seed_gives_the_same_training_points(capsule, device):
    _, distance, axis = capsule
    sampler = TrainingSampler(distance, float(axis.sdf.scale), QUICK)
    first, second = (sampler.draw(torch.Generator().manual_seed(7)) for _ in range(2))
    assert torch.equal(first.points, second.points) and torch.equal(first.values, second.values)


def test_collapsed_training_is_reported(capsule):
    _, distance, _ = capsule
    unstable = TrainingConfig(
        width=64,
        depth=3,
        steps=200,
        batch_size=512,
        learning_rate=1.0,
        other_learning_rate=1.0,
        n_surface=2000,
        n_interior=4000,
        n_volume=2000,
    )
    with pytest.raises(RuntimeError, match="collapsed"):
        NeuralSDFTrainer(unstable).fit(distance)


def test_saved_field_is_restored(capsule, device, tmp_path):
    _, distance, axis = capsule
    axis.sdf.save(tmp_path / "field.pt")
    restored = NeuralSDF.load(tmp_path / "field.pt", device)
    points = torch.as_tensor(
        np.random.default_rng(0).normal(size=(50, 3)), dtype=torch.float32, device=device
    )
    assert torch.equal(restored.value(points), axis.sdf.value(points))


def test_animation_is_written(capsule, tmp_path):
    shape, distance, axis = capsule
    view = FrontView(shape.mesh(), 2)
    animation = ExtractionAnimation(view, distance, n_steps=3, n_snapshots=3)
    for step in (1, 2, 3):
        animation.record(step, axis.sdf)
    section = clearest_branch(axis, view)
    animation.save(axis, section, tmp_path / "extraction.gif")
    TracingAnimation(axis.sdf, view, section).save(tmp_path / "sphere_tracing.gif")
    for name in ("extraction.gif", "sphere_tracing.gif"):
        with Image.open(tmp_path / name) as image:
            assert image.n_frames > 20


def test_history_brackets_the_flip(capsule):
    _, distance, axis = capsule
    section = Section.across(distance.bounds, normal_axis=1, coordinate=0.0)
    rays = section.trace(axis.sdf, n_rays=8)
    ray = rays.select(torch.tensor([0], device=distance.device))
    history = RayHistory.of(ray, axis.sdf)
    assert history.steps[-2] < float(ray.travelled) <= history.steps[-1]
    assert abs(history.bisection[-1] - float(ray.travelled)) < 1e-3


def test_rays_traced_on_a_section_end_on_the_axis(capsule):
    shape, distance, axis = capsule
    section = Section.across(distance.bounds, normal_axis=1, coordinate=0.0)
    rays = section.trace(axis.sdf, n_rays=40)
    assert len(rays) > 30
    assert np.abs(section.locate(rays.positions)[:, 0]).max() < 0.05 * shape.max_radius


@pytest.mark.parametrize("up", [0, 1, 2])
def test_front_view_is_not_mirrored(up):
    view = FrontView(Capsule().mesh(), up)
    right, top = np.eye(3)[0 if up != 0 else 1], np.eye(3)[up]
    np.testing.assert_allclose(view.project(np.stack([right, top])), np.eye(2))
    towards_viewer = np.cross(right, top)
    plane = view.plane(2 * towards_viewer, resolution=3)
    np.testing.assert_allclose(plane @ towards_viewer, 2)


def test_stages_run_on_their_own(capsule):
    _, distance, axis = capsule
    extractor = MedialAxisExtractor(CONFIG)
    flips, points = extractor.trace_axis(distance, axis.sdf)
    assert torch.equal(flips.positions, axis.flips.positions)
    skeleton = extractor.build_skeleton(axis.sdf, points)
    np.testing.assert_array_equal(skeleton.nodes, axis.skeleton.nodes)


def test_skeleton_can_use_the_exact_distance(capsule):
    _, distance, axis = capsule
    skeleton = MedialAxisExtractor(CONFIG).build_skeleton(distance, axis.points)
    assert (skeleton.n_components, int((skeleton.degrees == 1).sum())) == (1, 2)


def test_result_is_saved(capsule, tmp_path):
    capsule[2].save(tmp_path / "new" / "folder")
    names = {path.name for path in (tmp_path / "new" / "folder").iterdir()}
    assert names == {"skeleton.ply", "medial_axis_points.ply", "neural_sdf.pt"}
