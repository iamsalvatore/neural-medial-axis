"""Finds medial axis points by sphere tracing a distance field until its gradient flips.

A ray starts on the surface and travels inward along ``v = -grad(phi)``. The query is

    q(x) = < -grad(phi) / |grad(phi)|, v >

which equals one while the starting point is still the closest surface point, and turns
negative once the ray has passed the medial axis and a surface on the other side is closer.
Along the ray ``d(phi)/dt = -|grad(phi)| q``, so a ray cannot enter and leave the solid without
``q`` changing sign in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from ..config import TracingConfig
from ..export import write_ply
from .field import DistanceField


@dataclass(frozen=True)
class AxisPoints:
    """Sign flips found by the tracer; all arrays have one row per ray that flipped.

    ``radii`` is the distance from the axis point to the surface and ``travelled`` the distance
    from the seed. The two agree when the inscribed ball still touches the seed.
    """

    positions: torch.Tensor
    radii: torch.Tensor
    travelled: torch.Tensor
    seeds: torch.Tensor
    directions: torch.Tensor
    ray_index: torch.Tensor

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def contact_errors(self) -> torch.Tensor:
        """``|travelled - radius|``: zero when the inscribed ball touches the seed."""
        return (self.travelled - self.radii).abs()

    def touching_seed(self, relative: float, absolute: float) -> AxisPoints:
        """Keep the points whose contact error is at most ``relative * travelled + absolute``."""
        return self.select(self.contact_errors <= relative * self.travelled + absolute)

    def select(self, chosen: torch.Tensor) -> AxisPoints:
        """Keep the points picked by a mask or an index."""
        return AxisPoints(**{name: value[chosen] for name, value in vars(self).items()})

    def thinned(self, count: int) -> AxisPoints:
        """Keep at most ``count`` points, evenly picked."""
        if len(self) <= count:
            return self
        step = torch.linspace(0, len(self) - 1, count, device=self.positions.device)
        return self.select(step.long())

    def save_ply(self, path: str | Path) -> None:
        """Write positions and radii as a PLY point cloud."""
        write_ply(path, self.positions.cpu().numpy(), self.radii.cpu().numpy())


class SignFlipTracer:
    """Traces rays inward through a distance field up to the first sign flip of ``q``.

    Parameters
    ----------
    field : DistanceField
        The field to trace, in practice a :class:`~neural_medial_axis.NeuralSDF`.
    size : float
        Half extent of the shape in world units.
    config : TracingConfig
        Step sizes and iteration counts.
    """

    def __init__(
        self, field: DistanceField, size: float = 1.0, config: TracingConfig = TracingConfig()
    ) -> None:
        self._field = field
        self._config = config
        self._size = size
        self._min_step = config.min_step * size

    def trace_from(self, points: torch.Tensor) -> AxisPoints:
        """Project points onto the zero level set, then trace inward along the normal there."""
        seeds = self.project_to_surface(points)
        _, gradient = self._field.value_and_gradient(seeds)
        return self.trace(seeds, -torch.nn.functional.normalize(gradient, dim=-1))

    def axis_points(self, flips: AxisPoints) -> AxisPoints:
        """Keep the flips that lie on the medial axis: their inscribed ball touches the seed."""
        absolute = self._config.contact_absolute * self._size
        return flips.touching_seed(self._config.contact_relative, absolute)

    def project_to_surface(self, points: torch.Tensor) -> torch.Tensor:
        """Newton steps along the gradient towards ``phi = 0``."""
        for _ in range(self._config.projection_steps):
            value, gradient = self._field.value_and_gradient(points)
            squared_norm = gradient.square().sum(dim=-1).clamp(min=1e-6)
            points = points - (value / squared_norm)[:, None] * gradient
        return points

    def trace(self, seeds: torch.Tensor, directions: torch.Tensor) -> AxisPoints:
        """Return the first sign flip along each ray ``seeds + t * directions``."""
        before, after = self._bracket(seeds, directions)
        rays = after.isfinite().nonzero().squeeze(-1)
        seeds, directions = seeds[rays], directions[rays]
        travelled = self._bisect(seeds, directions, before[rays], after[rays])
        positions = seeds + travelled[:, None] * directions
        value, _ = self._field.value_and_gradient(positions)
        return AxisPoints(positions, -value, travelled, seeds, directions, rays)

    def query(
        self, seeds: torch.Tensor, directions: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Distance and ``q`` at parameter ``t`` of each ray."""
        value, gradient = self._field.value_and_gradient(seeds + t[:, None] * directions)
        inward = -torch.nn.functional.normalize(gradient, dim=-1)
        return value, (inward * directions).sum(dim=-1)

    def _bracket(
        self, seeds: torch.Tensor, directions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sphere trace until ``q <= 0``; ``after`` stays infinite for rays that never flip."""
        config = self._config
        before = torch.zeros(len(seeds), device=seeds.device)
        after = torch.full_like(before, torch.inf)
        t = torch.full_like(before, self._min_step)
        active = torch.arange(len(seeds), device=seeds.device)
        for _ in range(config.max_steps):
            if len(active) == 0:
                break
            value, q = self.query(seeds[active], directions[active], t[active])
            flipped = q <= 0
            after[active[flipped]] = t[active[flipped]]
            active, value = active[~flipped], value[~flipped]
            before[active] = t[active]
            t[active] += config.step_scale * value.abs().clamp(min=self._min_step)
        return before, after

    def _bisect(
        self,
        seeds: torch.Tensor,
        directions: torch.Tensor,
        before: torch.Tensor,
        after: torch.Tensor,
    ) -> torch.Tensor:
        """Halve the interval around each sign flip."""
        for _ in range(self._config.bisection_steps):
            middle = (before + after) / 2
            _, q = self.query(seeds, directions, middle)
            before = torch.where(q > 0, middle, before)
            after = torch.where(q > 0, after, middle)
        return (before + after) / 2
