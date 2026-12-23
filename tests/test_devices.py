"""The pipeline must run on GPUs of any maker."""

from __future__ import annotations

import pytest
import torch
import trimesh
from torch.utils._pytree import tree_leaves
from torch.utils._python_dispatch import TorchDispatchMode

from neural_medial_axis import (
    MedialAxisExtractor,
    MeshDistance,
    PipelineConfig,
    TracingConfig,
    TrainingConfig,
)
from neural_medial_axis.core.device import default_device
from neural_medial_axis.evaluation.evaluator import AxisEvaluator
from neural_medial_axis.evaluation.reference_shapes import Capsule

COARSE = trimesh.creation.capsule(1.2, 0.25, count=[12, 12])

SMALL = PipelineConfig(
    training=TrainingConfig(
        width=128, depth=4, steps=300, n_surface=20_000, n_interior=40_000, n_volume=10_000
    ),
    tracing=TracingConfig(n_rays=5_000, contact_relative=0.2, contact_absolute=0.05),
)


class NoDoubles(TorchDispatchMode):
    """Fails on 64-bit floats outside the processor, as Apple GPUs do."""

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        result = function(*args, **(kwargs or {}))
        for value in tree_leaves((args, kwargs, result)):
            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                assert value.dtype not in (torch.float64, torch.complex128), function
        return result


@pytest.mark.skipif(default_device().type == "cpu", reason="needs a GPU")
def test_gpu_needs_no_64_bit_floats():
    with NoDoubles():
        distance = MeshDistance(Capsule().mesh())
        axis = MedialAxisExtractor(SMALL).extract(distance)
        AxisEvaluator(axis, distance, 2_000).against_mesh()


def test_runs_on_the_processor():
    distance = MeshDistance(COARSE, "cpu")
    axis = MedialAxisExtractor(SMALL).extract(distance)
    assert axis.sdf.device.type == "cpu"
    assert axis.skeleton.n_components == 1


def test_surface_samples_do_not_depend_on_the_device(device):
    draws = [
        MeshDistance(COARSE, where).sample_surface(1000, torch.Generator().manual_seed(0))
        for where in ("cpu", device)
    ]
    torch.testing.assert_close(draws[0].positions, draws[1].positions.cpu())
