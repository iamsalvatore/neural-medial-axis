"""Writes both animations of an extraction."""

from __future__ import annotations

from pathlib import Path

import trimesh

from ..core.mesh_distance import MeshDistance
from ..core.neural_sdf import NeuralSDF
from ..pipeline import MedialAxis
from .animation import ExtractionAnimation
from .branch import clearest_branch
from .tracing_animation import TracingAnimation
from .view import FrontView


class AnimationRecorder:
    """Pass :meth:`record` as the observer of an extraction, then call :meth:`save`."""

    def __init__(
        self, mesh: trimesh.Trimesh, distance: MeshDistance, n_steps: int, up: int = 2
    ) -> None:
        self._view = FrontView(mesh, up)
        self._extraction = ExtractionAnimation(self._view, distance, n_steps)

    def record(self, step: int, sdf: NeuralSDF) -> None:
        """Observe one training step."""
        self._extraction.record(step, sdf)

    def save(self, axis: MedialAxis, folder: str | Path) -> None:
        """Write ``extraction.gif`` and ``sphere_tracing.gif``."""
        section = clearest_branch(axis, self._view)
        self._extraction.save(axis, section, Path(folder) / "extraction.gif")
        TracingAnimation(axis.sdf, self._view, section).save(Path(folder) / "sphere_tracing.gif")
