"""Animates how one ray is sphere traced until the gradient flips."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Rectangle

from ..core.neural_sdf import NeuralSDF
from ..core.tracing import AxisPoints, SignFlipTracer
from .film import Film
from .ray_history import RayHistory
from .section import Section
from .style import BLUE, FAINT, INK, MUTED, ORANGE
from .view import FrontView


class TracingAnimation:
    """Zooms into a branch and follows one ray, next to its alignment ``q`` with the gradient.

    Parameters
    ----------
    sdf : NeuralSDF
        The field to trace.
    view : FrontView
        How the whole solid is shown at the start.
    section : Section
        The cut to zoom into, facing the viewer.
    n_rays : int
        Number of rays that are started around the outline at the end.
    """

    def __init__(self, sdf: NeuralSDF, view: FrontView, section: Section, n_rays: int = 60) -> None:
        self._sdf = sdf
        self._view = view
        self._rays = section.trace(sdf, n_rays)
        central = torch.tensor([section.central_ray(self._rays)], device=sdf.device)
        self._ray: AxisPoints = self._rays.select(central)
        self._history = RayHistory.of(self._ray, sdf)
        self._flip = float(self._ray.travelled)
        self._section = section
        self._seed = section.locate(self._ray.seeds)[0]
        self._direction = section.project(self._ray.directions.cpu().numpy())[0]
        self._arrow_length = 0.2 * section.half_width

        figure = plt.figure(figsize=(11, 5.6), dpi=100)
        self._cut = figure.add_axes((0.02, 0.13, 0.4, 0.786))
        self._plot = figure.add_axes((0.53, 0.25, 0.44, 0.58))
        self._film = Film(figure)
        self._draw_background()
        self._path = self._cut.plot([], [], color=INK, linewidth=1.4, zorder=3)[0]
        self._dot = self._cut.plot([], [], "o", color=BLUE, markersize=8, zorder=6)[0]
        self._gradient = self._cut.quiver(
            [0],
            [0],
            [0],
            [0],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.011,
            zorder=5,
            visible=False,
        )
        self._curve = self._plot.plot([], [], color=FAINT, linewidth=2)[0]

    def save(self, path: str | Path) -> None:
        """Render all frames and write the GIF."""
        self._zoom_in()
        self._show_steps()
        self._show_bisection()
        self._show_all_rays()
        self._film.write(path)

    def _draw_background(self) -> None:
        self._cut.set_axis_off()
        origin = self._section.center
        self._view.draw_mesh(self._cut, darkest=0.6, brightest=0.95, origin=origin)
        left, right, bottom, top = self._section.extent
        frame = Rectangle(
            (left, bottom), right - left, top - bottom, fill=False, edgecolor=ORANGE, linewidth=2.5
        )
        self._cut.add_patch(frame).set_zorder(8)
        self._samples = np.linspace(0, 1.75 * self._flip, 600)
        self._alignment = self._evaluate(self._samples)[1]
        self._plot.set_title(r"Alignment $q$ of $-\nabla\phi$ with the ray", fontsize=15)
        self._plot.set(xlim=(0, self._samples[-1]), ylim=(-1.2, 1.2), yticks=[-1, 0, 1], xticks=[])
        self._plot.set_xlabel("distance travelled along the ray", fontsize=12)
        self._plot.spines[["top", "right"]].set_visible(False)
        self._plot.axhline(0, color=FAINT, linewidth=1, zorder=0)

    def _zoom_in(self, n_frames: int = 26) -> None:
        """From the whole solid to the branch, both drawn in the same coordinates."""
        left, right, bottom, top = self._view.extent
        middle = np.array([left + right, bottom + top]) / 2
        middle = middle - self._view.project(self._section.center)
        whole, close = max(right - left, top - bottom) / 2, self._section.half_width
        caption = "We follow one ray inside the marked branch, which is cut open lengthways."
        stages = np.linspace(0, 1, n_frames)
        opening = stages[n_frames // 2]
        for progress in stages:
            if progress == opening:
                self._section.draw(self._cut, self._sdf)
            half = whole * (close / whole) ** progress
            x, y = middle * (half - close) / (whole - close)
            self._cut.set(xlim=(x - half, x + half), ylim=(y - half, y + half))
            self._film.capture(caption, 2500 if progress == 0 else 60)
        self._section.draw_inward_directions(
            self._cut, self._sdf, resolution=19, color=INK, alpha=0.35, width=0.0045
        )
        self._film.capture(
            r"The thin arrows show $-\nabla\phi$, which points away from the closest surface.", 3500
        )

    def _show_steps(self) -> None:
        """Sphere tracing up to the first step beyond the flip."""
        self._gradient.set_visible(True)
        self._cut.plot(*self._seed, "s", color=INK, markersize=8, zorder=6)
        # The first steps are too short to be seen.
        steps = self._history.steps
        steps = steps[steps > 0.05 * self._flip]
        phi, alignment = self._evaluate(steps)
        previous, circle = 0.0, None
        for t, depth, q in zip(steps, -phi, alignment):
            caption = (
                r"The ray follows $-\nabla\phi$ inward, in steps of $0.7\,|\phi|$."
                r" The circle has radius $|\phi|$."
            )
            for position in np.linspace(previous, t, 6)[1:-1]:
                self._place(position)
                self._film.capture(caption, 60)
            if circle:
                circle.set(alpha=0.35, linewidth=1)
            color = BLUE if q > 0 else ORANGE
            self._place(t)
            circle = Circle(
                self._at(t), depth, fill=False, edgecolor=color, linewidth=2.2, zorder=4
            )
            self._cut.add_patch(circle)
            self._plot.plot(t, q, "o", color=color, markersize=7)
            if q > 0:
                self._film.capture(caption, 900)
            else:
                self._film.capture(
                    r"The gradient has turned against the ray, because the opposite surface is"
                    r" now closer: $q<0$.",
                    4000,
                )
            previous = t
        circle.set_visible(False)

    def _show_bisection(self, n_shown: int = 6) -> None:
        """The interval between the last two steps shrinking around the flip."""
        caption = "Bisection between the last two steps locates the sign flip."
        middles = self._history.bisection[:n_shown]
        for t, q in zip(middles, self._evaluate(middles)[1]):
            self._place(t)
            self._plot.plot(t, q, "o", color=BLUE if q > 0 else ORANGE, markersize=5)
            self._film.capture(caption, 600)
        self._place(self._flip)
        self._gradient.set_visible(False)
        self._dot.set(color=ORANGE, markersize=12)
        self._plot.axvline(self._flip, color=ORANGE, linewidth=1.6, zorder=0)
        self._plot.plot(self._flip, 0, "o", color=ORANGE, markersize=11, zorder=5)
        ball = Circle(
            self._at(self._flip),
            float(self._ray.radii),
            fill=False,
            edgecolor=ORANGE,
            linewidth=2.4,
            zorder=4,
        )
        self._cut.add_patch(ball)
        self._film.capture(
            "The sign flip lies on the medial axis: its ball touches the surface on both sides.",
            4000,
        )
        ball.set(alpha=0.5, linewidth=1.2)

    def _show_all_rays(self) -> None:
        """Every ray around the outline travelling to its flip."""
        start = self._section.locate(self._rays.seeds)
        end = self._section.locate(self._rays.positions)
        lines = self._cut.add_collection(LineCollection([], colors=MUTED, linewidths=0.9, zorder=3))
        dots = self._cut.scatter([], [], s=30, color=ORANGE, linewidths=0, zorder=7)
        caption = "The sign flips of all rays together form the medial axis."
        for progress in np.linspace(0, 1, 18):
            position = start + progress * (end - start)
            lines.set_segments(np.stack([start, position], axis=1))
            dots.set_offsets(position)
            self._film.capture(caption, 70)
        self._film.hold(4500)

    def _place(self, t: float) -> None:
        """Move the ray's end, the gradient arrow and the curve to distance ``t``."""
        position = self._at(t)
        self._path.set_data(*np.stack([self._seed, position]).T)
        self._dot.set_data(*position[:, None])
        point = self._ray.seeds + float(t) * self._ray.directions
        gradient = self._sdf.value_and_gradient(point)[1].cpu().numpy()[0]
        arrow = self._section.project(-gradient)
        arrow *= self._arrow_length / np.linalg.norm(arrow)
        self._gradient.set_offsets(position)
        self._gradient.set_UVC(*arrow[:, None])
        self._gradient.set_color(BLUE if arrow @ self._direction > 0 else ORANGE)
        self._dot.set_color(BLUE if arrow @ self._direction > 0 else ORANGE)
        reached = self._samples <= max(t, self._curve.get_xdata()[-1:].sum())
        self._curve.set_data(self._samples[reached], self._alignment[reached])

    def _at(self, t: float) -> np.ndarray:
        """In-plane position at distance ``t`` along the ray."""
        return self._seed + t * self._direction

    def _evaluate(self, distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance and alignment along the ray."""
        t = torch.as_tensor(distances, dtype=torch.float32, device=self._sdf.device)
        seeds, directions = (x.expand(len(t), 3) for x in (self._ray.seeds, self._ray.directions))
        phi, q = SignFlipTracer(self._sdf).query(seeds, directions, t)
        return phi.cpu().numpy(), q.cpu().numpy()
