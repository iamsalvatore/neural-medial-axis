"""Settings of the pipeline, with defaults, validation and TOML loading."""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from typing import Any


def default_settings() -> str:
    """Text of the TOML file that lists every setting with its default."""
    return files(__package__).joinpath("default.toml").read_text(encoding="utf-8")


@dataclass(frozen=True)
class TrainingConfig:
    """How the neural SDF is trained. Lengths are fractions of the mesh's half extent."""

    width: int = 512
    depth: int = 5
    frequency: float = 30.0
    steps: int = 8_000
    warmup_steps: int = 100
    batch_size: int = 8_192
    learning_rate: float = 1e-3
    other_learning_rate: float = 1e-4
    value_weight: float = 30.0
    n_surface: int = 200_000
    n_interior: int = 500_000
    n_volume: int = 150_000
    interior_depths: tuple[float, float] = (1e-3, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "interior_depths", tuple(self.interior_depths))
        if self.depth < 2 or self.steps < 1:
            raise ValueError("depth must be at least 2 and steps at least 1")
        if not 0 < self.interior_depths[0] < self.interior_depths[1]:
            raise ValueError("interior_depths must be increasing and positive")


@dataclass(frozen=True)
class TracingConfig:
    """How rays are traced. Lengths are fractions of the mesh's half extent.

    ``step_scale`` stays below one because a full step from just before the axis would land on the
    opposite surface. A sign flip counts as an axis point if its inscribed ball still touches the
    seed: radius and distance travelled may differ by ``contact_relative`` times that distance
    plus ``contact_absolute``, which allows for the error of the network.
    """

    n_rays: int = 1_000_000
    step_scale: float = 0.7
    min_step: float = 2e-4
    max_steps: int = 128
    bisection_steps: int = 12
    projection_steps: int = 3
    contact_relative: float = 0.03
    contact_absolute: float = 1e-3

    def __post_init__(self) -> None:
        if not 0 < self.step_scale < 1:
            raise ValueError("step_scale must lie strictly between 0 and 1")
        if self.min_step <= 0:
            raise ValueError("min_step must be positive")


@dataclass(frozen=True)
class SkeletonConfig:
    """How axis points are joined. Lengths are in units of the local inscribed radius.

    ``node_spacing`` is the smallest distance between the points a curve may pass through, and
    ``branch_reach`` how far a point must be from every curve to start a branch of its own.
    """

    node_spacing: float = 0.2
    branch_reach: float = 3.0
    neighbours: int = 12
    smoothing_steps: int = 10

    def __post_init__(self) -> None:
        if self.node_spacing <= 0 or self.branch_reach <= 0 or self.neighbours < 1:
            raise ValueError("node_spacing, branch_reach and neighbours must be positive")


@dataclass(frozen=True)
class PipelineConfig:
    """All settings of an extraction."""

    seed: int = 0
    training: TrainingConfig = field(default_factory=TrainingConfig)
    tracing: TracingConfig = field(default_factory=TracingConfig)
    skeleton: SkeletonConfig = field(default_factory=SkeletonConfig)

    @classmethod
    def from_toml(cls, path: str | Path) -> PipelineConfig:
        """Read settings from a TOML file; settings it leaves out keep their defaults."""
        values = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        sections = {
            "training": TrainingConfig,
            "tracing": TracingConfig,
            "skeleton": SkeletonConfig,
        }
        for name, section in sections.items():
            if name in values:
                values[name] = _build(section, values[name], f"[{name}]")
        return _build(cls, values, "the top level")


def _build(kind: type, values: dict[str, Any], where: str) -> Any:
    unknown = set(values) - {entry.name for entry in dataclasses.fields(kind)}
    if unknown:
        raise ValueError(f"unknown settings in {where}: {', '.join(sorted(unknown))}")
    return kind(**values)
