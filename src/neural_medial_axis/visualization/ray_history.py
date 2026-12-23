"""Where the tracer evaluated the field along one ray."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..core.field import DistanceField
from ..core.neural_sdf import NeuralSDF
from ..core.tracing import AxisPoints, SignFlipTracer


@dataclass(frozen=True)
class RayHistory:
    """Distances from the seed at which one ray was evaluated, in order.

    ``steps`` are the sphere tracing steps up to the first one beyond the flip, and ``bisection``
    the positions tried afterwards to locate the flip.
    """

    steps: np.ndarray
    bisection: np.ndarray

    @classmethod
    def of(cls, ray: AxisPoints, sdf: NeuralSDF) -> RayHistory:
        """Trace a single ray again and record every evaluation."""
        recorder = _Recorder(sdf)
        SignFlipTracer(recorder, float(sdf.scale)).trace(ray.seeds, ray.directions)
        offsets = torch.cat(recorder.points) - ray.seeds
        travelled = (offsets * ray.directions).sum(dim=-1).cpu().numpy()
        n_steps = int(np.argmax(travelled > float(ray.travelled))) + 1
        return cls(travelled[:n_steps], travelled[n_steps:-1])


class _Recorder:
    """Distance field that remembers the points it was asked for."""

    def __init__(self, field: DistanceField) -> None:
        self._field = field
        self.points: list[torch.Tensor] = []

    def value_and_gradient(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.points.append(points)
        return self._field.value_and_gradient(points)
