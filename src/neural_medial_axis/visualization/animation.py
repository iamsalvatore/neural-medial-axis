"""Animates an extraction in four stages: mesh, neural SDF, sphere tracing, medial axis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Circle, Rectangle

from ..core.device import random_generator
from ..core.mesh_distance import MeshDistance
from ..core.neural_sdf import NeuralSDF
from ..pipeline import MedialAxis
from .film import Film
from .section import Section
from .style import BLUE, BLUE_TO_RED, DARK_BLUE, FAINT, INK, MUTED, ORANGE
from .view import FrontView

_STAGES = ("1  Input mesh", "2  Neural SDF", "3  Sphere tracing", "4  Medial axis")


class ExtractionAnimation:
    """Records a training run and renders it, with the traced result, as a GIF.

    Pass :meth:`record` as the observer of an extraction, then call :meth:`save`.

    Parameters
    ----------
    view : FrontView
        How the input is shown.
    distance : MeshDistance
        Exact distance of the input.
    n_steps : int
        Number of training steps that will be observed.
    n_snapshots : int
        Number of training frames, denser in early training where the field changes most.
    """

    def __init__(
        self, view: FrontView, distance: MeshDistance, n_steps: int, n_snapshots: int = 40
    ) -> None:
        self._view = view
        self._n_steps = n_steps
        steps = np.geomspace(1, n_steps, n_snapshots).round().astype(int)
        self._snapshot_steps = set(steps.tolist())
        self._snapshots: list[tuple[int, np.ndarray]] = []
        plane = view.plane(_thickest_point(distance), resolution=300)
        self._plane = torch.as_tensor(plane, dtype=torch.float32, device=distance.device)

    def record(self, step: int, sdf: NeuralSDF) -> None:
        """Store the field on the plane facing the viewer if this step is one of the frames."""
        if step in self._snapshot_steps:
            values = sdf.value(self._plane.reshape(-1, 3)).reshape(self._plane.shape[:2])
            self._snapshots.append((step, values.cpu().numpy()))

    def save(self, axis: MedialAxis, section: Section, path: str | Path) -> None:
        """Render all frames, with the tracing shown on ``section``, and write the GIF."""
        film = _Stages()
        for panel in (film.panels[0], film.panels[1], film.panels[3]):
            self._view.frame(panel)
        film.panels[2].set_axis_off()

        film.start_stage(0)
        self._view.draw_mesh(film.panels[0])
        film.capture("The input is a triangle mesh.", 1800)

        film.start_stage(1)
        self._show_training(film)

        film.start_stage(2)
        x, y = self._view.project(section.center)
        size = 2 * section.half_width
        corner = (x - section.half_width, y - section.half_height)
        film.panels[0].add_patch(
            Rectangle(corner, size, size, fill=False, edgecolor=ORANGE, linewidth=2)
        )
        self._view.draw_mesh(film.panels[2], darkest=0.8, brightest=0.95, origin=section.center)
        _show_tracing(film, section, axis.sdf)

        film.start_stage(3)
        self._show_axis(film, axis)
        film.write(path)

    def _show_training(self, film: _Stages) -> None:
        """The field on a vertical plane, blue inside and red outside."""
        panel, extent = film.panels[1], self._view.extent
        height = extent[3] - extent[2]
        norm = TwoSlopeNorm(0, vmin=-0.05 * height, vmax=0.5 * height)
        artists = []
        for step, phi in self._snapshots:
            for artist in artists:
                artist.remove()
            artists = [
                panel.imshow(phi, extent=extent, origin="lower", cmap=BLUE_TO_RED, norm=norm)
            ]
            if phi.min() < 0 < phi.max():
                artists.append(
                    panel.contour(phi, levels=[0], extent=extent, colors=INK, linewidths=1)
                )
            last = step == self._snapshots[-1][0]
            film.capture(
                r"A network learns the signed distance $\phi$, negative inside (blue)."
                f"   Step {step:,} of {self._n_steps:,}",
                1800 if last else 90,
            )

    def _show_axis(self, film: _Stages, axis: MedialAxis, n_points: int = 15_000) -> None:
        """Rays of the whole solid moving to their flips, then the skeleton."""
        panel = film.panels[3]
        self._view.draw_mesh(panel, darkest=0.88, brightest=0.96)
        points = axis.points.thinned(n_points)
        start = self._view.project(points.seeds.cpu().numpy())
        end = self._view.project(points.positions.cpu().numpy())
        cloud = panel.scatter(*start.T, s=1.2, color=ORANGE, linewidths=0)
        for progress in np.linspace(0, 1, 22):
            cloud.set_offsets(start + progress * (end - start))
            film.capture(
                "Repeated over the whole surface, the sign flips form the medial axis.", 80
            )
        film.hold(2000)
        cloud.set_alpha(0.3)
        segments = self._view.project(axis.skeleton.nodes)[axis.skeleton.edges]
        panel.add_collection(
            LineCollection(segments, colors=DARK_BLUE, linewidths=1.5, capstyle="round")
        )
        film.capture("Joining the flips gives a connected skeleton (dark blue).", 4000)


class _Stages(Film):
    """Four panels side by side whose titles light up one after the other."""

    def __init__(self) -> None:
        figure, panels = plt.subplots(
            1, 4, figsize=(12, 4.9), dpi=100, width_ratios=[1, 1, 1.32, 1]
        )
        figure.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.12, wspace=0.05)
        super().__init__(figure)
        self.panels: list[Axes] = list(panels)
        self._titles = [
            figure.text(panel.get_position().x0, 0.94, title, color=FAINT, fontsize=15)
            for panel, title in zip(panels, _STAGES)
        ]

    def start_stage(self, index: int) -> None:
        """Highlight the title of a stage."""
        self._titles[index].set_color(INK)


def _show_tracing(film: _Stages, section: Section, sdf: NeuralSDF, n_rays: int = 50) -> None:
    """Rays stepping inward on a cut through the solid until they flip."""
    panel = film.panels[2]
    section.draw(panel, sdf)
    rays = section.trace(sdf, n_rays)
    seeds, ends = section.locate(rays.seeds), section.locate(rays.positions)
    flip = rays.travelled.cpu().numpy()
    towards = (ends - seeds) / flip[:, None]
    lines = panel.add_collection(LineCollection([], colors=MUTED, linewidths=0.9))
    moving = panel.scatter([], [], s=12, color=BLUE, linewidths=0, zorder=3)
    flipped = panel.scatter([], [], s=24, color=ORANGE, linewidths=0, zorder=4)
    circle = panel.add_patch(
        Circle((0, 0), 0, fill=False, edgecolor=DARK_BLUE, linewidth=1.8, zorder=5)
    )
    example = section.central_ray(rays)
    film.capture("Rays are traced inside the solid, shown here for the marked branch.", 2500)
    # Up to the flip the depth along these rays equals the distance travelled, so each step
    # multiplies that distance by 1.7. The first steps are too short to be visible.
    travelled = np.full(len(flip), 0.04 * section.half_width)
    while True:
        done = travelled >= flip
        reached = np.minimum(travelled, flip)
        positions = seeds + reached[:, None] * towards
        lines.set_segments(np.stack([seeds, positions], axis=1))
        moving.set_offsets(positions[~done])
        flipped.set_offsets(positions[done])
        circle.set(center=positions[example], radius=reached[example])
        if done.all():
            break
        film.capture(
            r"Each ray advances by $0.7\,|\phi|$, where $|\phi|$ is the distance to the surface"
            r" (circle).",
            900,
        )
        travelled = np.where(done, travelled, 1.7 * travelled)
    circle.set_edgecolor(ORANGE)
    film.capture(
        r"Sign flip: $-\nabla\phi$ turns against the ray, because another surface is now closer.",
        4000,
    )


def _thickest_point(distance: MeshDistance, n_samples: int = 50_000) -> np.ndarray:
    """Point deepest inside the solid, among random ones."""
    generator = random_generator(0)
    lower, upper = torch.tensor(distance.bounds, dtype=torch.float32, device=distance.device)
    unit = torch.rand(n_samples, 3, generator=generator).to(distance.device)
    points = lower + (upper - lower) * unit
    return points[distance.value_and_gradient(points)[0].argmin()].cpu().numpy()
