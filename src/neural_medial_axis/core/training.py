"""Trains a neural SDF on exact distances and gradients of a mesh."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..config import TrainingConfig
from .device import fast_matrix_products, random_generator
from .mesh_distance import MeshDistance
from .neural_sdf import NeuralSDF, SineMLP

logger = logging.getLogger(__name__)

StepObserver = Callable[[int, NeuralSDF], None]


@dataclass(frozen=True)
class TrainingSet:
    """Points with their exact signed distance and gradient."""

    points: torch.Tensor
    values: torch.Tensor
    gradients: torch.Tensor


class TrainingSampler:
    """Draws labelled points on the surface, along inward normals, and in the bounding box."""

    def __init__(self, distance: MeshDistance, size: float, config: TrainingConfig) -> None:
        self._distance = distance
        self._size = size
        self._config = config

    def draw(self, generator: torch.Generator) -> TrainingSet:
        """Draw a training set."""
        surface = self._distance.sample_surface(self._config.n_surface, generator)
        others = torch.cat([self._along_normals(generator), self._in_box(generator)])
        values, gradients = self._distance.value_and_gradient(others)
        return TrainingSet(
            torch.cat([surface.positions, others]),
            torch.cat([torch.zeros(len(surface.positions), device=others.device), values]),
            torch.cat([surface.normals, gradients]),
        )

    def _along_normals(self, generator: torch.Generator) -> torch.Tensor:
        """Move surface points inward by log-uniform depths.

        This samples thin and thick parts equally well. Points that come out on the other side
        are kept: they are the samples just outside the surface.
        """
        count = self._config.n_interior
        start = self._distance.sample_surface(count, generator)
        shallow, deep = (self._size * depth for depth in self._config.interior_depths)
        u = torch.rand(count, 1, generator=generator).to(self._distance.device)
        return start.positions - shallow * (deep / shallow) ** u * start.normals

    def _in_box(self, generator: torch.Generator) -> torch.Tensor:
        device = self._distance.device
        lower, upper = torch.tensor(self._distance.bounds, dtype=torch.float32, device=device)
        margin = 0.05 * (upper - lower).max()
        u = torch.rand(self._config.n_volume, 3, generator=generator).to(device)
        return lower - margin + u * (upper - lower + 2 * margin)


class NeuralSDFTrainer:
    """Fits a :class:`NeuralSDF` to a mesh.

    The medial axis is read from the sign of the gradient, so the gradient is trained directly
    alongside the distance.
    """

    def __init__(self, config: TrainingConfig = TrainingConfig(), seed: int = 0) -> None:
        self._config = config
        self._seed = seed

    def fit(self, distance: MeshDistance, observer: StepObserver | None = None) -> NeuralSDF:
        """Return a trained field; ``observer`` is called with it after every step."""
        generator = random_generator(self._seed)
        sdf = NeuralSDF.for_bounds(self._new_network(), distance.bounds).to(distance.device)
        data = TrainingSampler(distance, float(sdf.scale), self._config).draw(generator)
        with fast_matrix_products():
            gradient_error = self._optimise(sdf, data, observer)
        # A constant field has a gradient error of one, and noise in place of a direction.
        if not gradient_error < 0.5:
            raise RuntimeError("training collapsed; lower the learning rate or enlarge the batch")
        return sdf.eval().requires_grad_(False)

    def _new_network(self) -> SineMLP:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self._seed)
            return SineMLP(self._config.width, self._config.depth, self._config.frequency)

    def _optimise(
        self,
        sdf: NeuralSDF,
        data: TrainingSet,
        observer: StepObserver | None,
    ) -> float:
        """Run all training steps and return the last gradient error."""
        config = self._config
        generator = random_generator(self._seed, sdf.device)
        optimisers = self._optimisers(sdf)
        schedules = [
            torch.optim.lr_scheduler.LambdaLR(optimiser, self._rate_factor)
            for optimiser in optimisers
        ]
        for step in range(1, config.steps + 1):
            index = torch.randint(
                len(data.points), (config.batch_size,), generator=generator, device=sdf.device
            )
            value_error, gradient_error = self._errors(sdf, data, index)
            sdf.zero_grad(set_to_none=True)
            (config.value_weight * value_error + gradient_error).backward()
            for optimiser, schedule in zip(optimisers, schedules):
                optimiser.step()
                schedule.step()
            if observer:
                observer(step, sdf)
            if step % 1000 == 0:
                errors = value_error.item(), gradient_error.item()
                logger.info("step %d: distance error %.1e, gradient error %.3f", step, *errors)
        return gradient_error.item()

    @staticmethod
    def _errors(
        sdf: NeuralSDF, data: TrainingSet, index: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean error of the distance, relative to the size of the shape, and of the gradient."""
        points = data.points[index].requires_grad_(True)
        value = sdf(points)
        (gradient,) = torch.autograd.grad(value.sum(), points, create_graph=True)
        value_error = (value - data.values[index]).abs().mean() / sdf.scale
        return value_error, (gradient - data.gradients[index]).norm(dim=-1).mean()

    def _optimisers(self, sdf: NeuralSDF) -> list[torch.optim.Optimizer]:
        """Muon for the hidden weight matrices, Adam for everything else."""
        matrices, others = [], []
        for parameter in sdf.parameters():
            is_hidden_matrix = parameter.ndim == 2 and min(parameter.shape) > 3
            (matrices if is_hidden_matrix else others).append(parameter)
        return [
            torch.optim.Muon(matrices, lr=self._config.learning_rate, weight_decay=0.0),
            torch.optim.Adam(others, lr=self._config.other_learning_rate, fused=True),
        ]

    def _rate_factor(self, step: int) -> float:
        """Linear warm-up times cosine decay."""
        warmup = min(1.0, (step + 1) / self._config.warmup_steps)
        return warmup * 0.5 * (1 + math.cos(math.pi * step / self._config.steps))
