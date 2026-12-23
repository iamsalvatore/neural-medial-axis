"""Measures how accurate an extracted medial axis is."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..core.device import random_generator
from ..core.mesh_distance import MeshDistance
from ..core.tracing import AxisPoints, SignFlipTracer
from ..pipeline import MedialAxis
from .reference_shapes import ReferenceShape


@dataclass(frozen=True)
class ErrorSummary:
    """Mean, 95th percentile and maximum of a set of non-negative errors."""

    mean: float
    p95: float
    max: float

    @classmethod
    def of(cls, errors: np.ndarray) -> ErrorSummary:
        """Summarise ``errors``."""
        errors = np.asarray(errors, dtype=np.float64)
        return cls(float(errors.mean()), float(np.percentile(errors, 95)), float(errors.max()))


@dataclass(frozen=True)
class SkeletonReport:
    """Topology of a skeleton and its agreement with the exact mesh distance (world units)."""

    nodes: int
    components: int
    tips: int
    junctions: int
    inside_rate: float
    radius_error: ErrorSummary


@dataclass(frozen=True)
class ReferenceReport:
    """Errors against a known axis, as fractions of the shape's largest inscribed radius."""

    flip_rate: float
    kept_rate: float
    axis_error: ErrorSummary
    completeness: ErrorSummary
    radius_error: ErrorSummary
    skeleton_error: ErrorSummary
    skeleton: SkeletonReport


@dataclass(frozen=True)
class MeshReport:
    """Errors against the exact mesh distance, in world units except for the rates."""

    flip_rate: float
    kept_rate: float
    inside_rate: float
    field_error: ErrorSummary
    gradient_cosine: float
    flip_offset: ErrorSummary
    flip_offset_median: float
    two_sided_rate: float
    radius_error: ErrorSummary
    mean_radius: float
    surface_gap: ErrorSummary
    skeleton: SkeletonReport


class AxisEvaluator:
    """Compares a medial axis with ground truth.

    Parameters
    ----------
    axis : MedialAxis
        The extraction to judge.
    distance : MeshDistance
        Exact distance of the mesh it came from.
    n_samples : int
        Number of fresh surface points and rays used by the measurements.
    """

    def __init__(self, axis: MedialAxis, distance: MeshDistance, n_samples: int = 10_000) -> None:
        self._axis = axis
        self._distance = distance
        self._n_samples = n_samples
        # A seed of its own, so that no measurement reuses training or extraction samples.
        generator = random_generator(987_654_321)
        self._surface = distance.sample_surface(n_samples, generator)
        tracer = SignFlipTracer(axis.sdf, float(axis.sdf.scale))
        self._flips = tracer.trace_from(self._surface.positions)

    def against_reference(self, shape: ReferenceShape) -> ReferenceReport:
        """Errors against the closed-form axis of ``shape``."""
        positions = self._axis.points.positions.cpu().numpy().astype(np.float64)
        radii = self._axis.points.radii.cpu().numpy()
        to_flips, _ = cKDTree(positions).query(shape.axis_samples(self._n_samples))
        scale = shape.max_radius
        return ReferenceReport(
            flip_rate=self._flip_rate,
            kept_rate=self._kept_rate,
            axis_error=ErrorSummary.of(shape.distance_to_axis(positions) / scale),
            completeness=ErrorSummary.of(to_flips / scale),
            radius_error=ErrorSummary.of(np.abs(radii + shape.signed_distance(positions)) / scale),
            skeleton_error=ErrorSummary.of(
                shape.distance_to_axis(self._axis.skeleton.nodes) / scale
            ),
            skeleton=self.skeleton_report(),
        )

    def against_mesh(self) -> MeshReport:
        """Errors against the exact distance, for meshes without a known axis."""
        points = self._axis.points
        chosen = torch.linspace(0, len(points) - 1, min(self._n_samples, len(points))).long()
        sample = points.select(chosen.to(self._distance.device))
        exact, _ = self._distance.value_and_gradient(sample.positions)
        field_error, cosine = self._field_errors()
        offsets = self._flip_offsets()
        return MeshReport(
            flip_rate=self._flip_rate,
            kept_rate=self._kept_rate,
            inside_rate=float((exact < 0).float().mean()),
            field_error=ErrorSummary.of(field_error.cpu().numpy()),
            gradient_cosine=float(cosine.median()),
            flip_offset=ErrorSummary.of(offsets.cpu().numpy()),
            flip_offset_median=float(offsets.median()),
            two_sided_rate=self._two_sided_rate(sample),
            radius_error=ErrorSummary.of((sample.radii + exact).abs().cpu().numpy()),
            mean_radius=float(-exact.mean()),
            surface_gap=ErrorSummary.of(self.surface_gaps()),
            skeleton=self.skeleton_report(),
        )

    def skeleton_report(self, points_per_edge: int = 5) -> SkeletonReport:
        """Check the skeleton's nodes, and points along its edges, against the exact distance."""
        skeleton, t = self._axis.skeleton, np.linspace(0, 1, points_per_edge)[:, None, None]
        start, end = skeleton.nodes[skeleton.edges.T]
        along = np.concatenate([skeleton.nodes, ((1 - t) * start + t * end).reshape(-1, 3)])
        query = torch.as_tensor(along, dtype=torch.float32, device=self._distance.device)
        exact = self._distance.value_and_gradient(query)[0].cpu().numpy()
        return SkeletonReport(
            nodes=len(skeleton.nodes),
            components=int(skeleton.n_components),
            tips=int((skeleton.degrees == 1).sum()),
            junctions=int((skeleton.degrees > 2).sum()),
            inside_rate=float((exact < 0).mean()),
            radius_error=ErrorSummary.of(np.abs(skeleton.radii + exact[: len(skeleton.nodes)])),
        )

    def surface_gaps(self, n_surface: int = 5000) -> np.ndarray:
        """Distance from surface points to the solid rebuilt from all inscribed balls."""
        points = self._axis.points
        gaps = []
        for batch in self._surface.positions[:n_surface].split(50):
            nearest = [
                (torch.cdist(batch, centers) - radii).min(dim=1).values
                for centers, radii in zip(
                    points.positions.split(200_000), points.radii.split(200_000)
                )
            ]
            gaps.append(torch.stack(nearest).min(dim=0).values.abs())
        return torch.cat(gaps).cpu().numpy()

    @property
    def _flip_rate(self) -> float:
        return len(self._flips) / self._n_samples

    @property
    def _kept_rate(self) -> float:
        return len(self._axis.points) / len(self._axis.flips)

    def _field_errors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance error and gradient cosine at random points between surface and axis."""
        generator = random_generator(123_456_789)
        flips = self._flips
        t = torch.rand(len(flips), generator=generator).to(self._distance.device)
        points = flips.seeds + (t * flips.travelled)[:, None] * flips.directions
        value, gradient = self._axis.sdf.value_and_gradient(points)
        exact_value, exact_gradient = self._distance.value_and_gradient(points)
        cosine = torch.nn.functional.cosine_similarity(gradient, exact_gradient, dim=-1)
        return (value - exact_value).abs(), cosine

    def _flip_offsets(self) -> torch.Tensor:
        """Per ray, how far the neural sign flip lies from the exact one along the same ray."""
        flips = self._flips
        exact = SignFlipTracer(self._distance, float(self._axis.sdf.scale)).trace(
            flips.seeds, flips.directions
        )
        return (flips.travelled[exact.ray_index] - exact.travelled).abs()

    def _two_sided_rate(self, points: AxisPoints) -> float:
        """Share of points where the exact closest surface switches sides.

        The exact gradient is compared just before and just after the point along its ray; it must
        turn by more than 60 degrees.
        """
        reach = (0.03 * points.travelled).clamp(min=8e-4 * float(self._axis.sdf.scale))[:, None]
        _, before = self._distance.value_and_gradient(points.positions - reach * points.directions)
        _, after = self._distance.value_and_gradient(points.positions + reach * points.directions)
        return float(((before * after).sum(dim=-1) < 0.5).float().mean())
