"""Runs the pipeline on known shapes and on a mesh, and writes metrics and figures."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib.figure import Figure

from ..core.mesh_distance import MeshDistance
from ..core.neural_sdf import NeuralSDF
from ..pipeline import MedialAxisExtractor
from ..visualization.figures import plot_known_shapes, plot_overview
from ..visualization.section import Section
from ..visualization.view import FrontView
from .evaluator import AxisEvaluator
from .reference_shapes import REFERENCE_SHAPES

logger = logging.getLogger(__name__)


class Verification:
    """Collects the metrics and figures of several extractions in one folder."""

    def __init__(self, extractor: MedialAxisExtractor, device: str, out: Path) -> None:
        self._extractor = extractor
        self._device = device
        self._out = out
        self._metrics: dict[str, dict] = {}
        out.mkdir(parents=True, exist_ok=True)

    def check_known_shapes(self) -> None:
        """Compare with shapes whose medial axis is known."""
        drawn = []
        for shape in (shape_type() for shape_type in REFERENCE_SHAPES):
            distance = MeshDistance(shape.mesh(), self._device)
            axis = self._extractor.extract(distance)
            self._record(shape.name, AxisEvaluator(axis, distance).against_reference(shape))
            section = Section.across(distance.bounds, *shape.section)
            grid = section.grid(400)
            points = grid.reshape(-1, 3)
            to_axis = np.where(
                shape.signed_distance(points) < 0, shape.distance_to_axis(points), np.inf
            )
            drawn.append((shape.name, axis.sdf, section, to_axis.reshape(grid.shape[:2])))
        self._save(plot_known_shapes(drawn), "known_shapes")

    def check_mesh(
        self, mesh: trimesh.Trimesh, name: str, up: int, sdf: NeuralSDF | None = None
    ) -> None:
        """Compare with the exact distance of a mesh whose axis is unknown."""
        distance = MeshDistance(mesh, self._device)
        axis = self._extractor.extract(distance, sdf)
        self._record(name, AxisEvaluator(axis, distance).against_mesh())
        self._save(plot_overview(axis, FrontView(mesh, up)), f"{name}_overview")

    def _record(self, name: str, report: object) -> None:
        self._metrics[name] = dataclasses.asdict(report)
        text = json.dumps(self._metrics, indent=2)
        (self._out / "metrics.json").write_text(text + "\n", encoding="utf-8")
        logger.info("%s: %s", name, json.dumps(self._metrics[name], indent=2))

    def _save(self, figure: Figure, name: str) -> None:
        figure.savefig(self._out / f"{name}.png", dpi=130)
        plt.close(figure)
