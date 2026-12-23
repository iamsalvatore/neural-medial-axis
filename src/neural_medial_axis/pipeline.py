"""The extraction from end to end: mesh, neural SDF, sign flips, skeleton."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PipelineConfig
from .core.device import random_generator
from .core.field import DistanceField
from .core.mesh_distance import MeshDistance
from .core.neural_sdf import NeuralSDF
from .core.skeleton import Skeleton, SkeletonBuilder
from .core.tracing import AxisPoints, SignFlipTracer
from .core.training import NeuralSDFTrainer, StepObserver


@dataclass(frozen=True)
class MedialAxis:
    """Result of an extraction.

    ``flips`` holds the sign flip of every ray, ``points`` the medial axis, which are those flips
    whose inscribed ball touches its seed, and ``skeleton`` the connected curves through them.
    """

    sdf: NeuralSDF
    flips: AxisPoints
    points: AxisPoints
    skeleton: Skeleton

    def save(self, folder: str | Path) -> None:
        """Write the skeleton and the axis points as PLY files, and the trained network."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.skeleton.save_ply(folder / "skeleton.ply")
        self.points.save_ply(folder / "medial_axis_points.ply")
        self.sdf.save(folder / "neural_sdf.pt")


class MedialAxisExtractor:
    """Extracts the medial axis of a mesh through a neural SDF.

    :meth:`extract` runs three stages. Each is also a method of its own, so that a stage can be
    repeated with other settings, or replaced in a subclass, without touching the others.
    """

    def __init__(self, config: PipelineConfig = PipelineConfig()) -> None:
        self._config = config

    def extract(
        self,
        distance: MeshDistance,
        sdf: NeuralSDF | None = None,
        observer: StepObserver | None = None,
    ) -> MedialAxis:
        """Extract the medial axis, training a field unless ``sdf`` is given.

        ``observer`` is called after every training step.
        """
        if sdf is None:
            sdf = self.train_field(distance, observer)
        flips, points = self.trace_axis(distance, sdf)
        return MedialAxis(sdf, flips, points, self.build_skeleton(sdf, points))

    def train_field(
        self, distance: MeshDistance, observer: StepObserver | None = None
    ) -> NeuralSDF:
        """Stage 1: fit the neural SDF to the exact distance."""
        return NeuralSDFTrainer(self._config.training, self._config.seed).fit(distance, observer)

    def trace_axis(self, distance: MeshDistance, sdf: NeuralSDF) -> tuple[AxisPoints, AxisPoints]:
        """Stage 2: trace rays from the surface; return all sign flips and the axis points."""
        generator = random_generator(self._config.seed)
        starts = distance.sample_surface(self._config.tracing.n_rays, generator).positions
        tracer = SignFlipTracer(sdf, float(sdf.scale), self._config.tracing)
        flips = tracer.trace_from(starts)
        return flips, tracer.axis_points(flips)

    def build_skeleton(self, field: DistanceField, points: AxisPoints) -> Skeleton:
        """Stage 3: join the axis points into connected curves."""
        return SkeletonBuilder(field, self._config.skeleton).build(points)
