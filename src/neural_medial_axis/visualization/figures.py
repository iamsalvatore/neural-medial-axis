"""Still figures of the result on a mesh and on known shapes."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from ..core.neural_sdf import NeuralSDF
from ..pipeline import MedialAxis
from .section import Section
from .style import DARK_BLUE, MUTED, ORANGE, ORANGES
from .view import FrontView


def plot_overview(axis: MedialAxis, view: FrontView, n_points: int = 150_000) -> Figure:
    """The mesh, its medial axis coloured by inscribed radius, and the skeleton."""
    figure, panels = plt.subplots(1, 3, figsize=(13, 6.4), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for panel in panels:
        view.frame(panel)
    view.draw_mesh(panels[0])
    for panel in panels[1:]:
        view.draw_mesh(panel, darkest=0.86, brightest=0.95)

    points = axis.points.thinned(n_points)
    radii = points.radii.cpu().numpy()
    colors = ScalarMappable(Normalize(0, float(np.quantile(radii, 0.99))), ORANGES)
    # Thick parts are drawn last because they lie deepest inside the solid.
    order = radii.argsort()
    x, y = view.project(points.positions.cpu().numpy()[order]).T
    panels[1].scatter(x, y, s=0.6, c=colors.to_rgba(radii[order]), linewidths=0)
    bar = panels[1].inset_axes((0.02, 0.02, 0.025, 0.3))
    figure.colorbar(colors, cax=bar, extend="max").outline.set_visible(False)
    bar.set_title("Inscribed radius", fontsize=10, color=MUTED)

    segments = view.project(axis.skeleton.nodes)[axis.skeleton.edges]
    panels[2].add_collection(
        LineCollection(segments, colors=DARK_BLUE, linewidths=1.5, capstyle="round")
    )
    panels[0].set_title("Input mesh")
    panels[1].set_title(f"Medial axis ({len(axis.points):,} points)")
    panels[2].set_title("Skeleton")
    return figure


def plot_known_shapes(results: Sequence[tuple[str, NeuralSDF, Section, np.ndarray]]) -> Figure:
    """Traced rays on shapes whose medial axis is known.

    Each result holds a name, the neural SDF, the section to show, and the exact distance to the
    known axis on ``section.grid``.
    """
    widths = [max(s.half_width / max(s.half_width, s.half_height), 0.5) for _, _, s, _ in results]
    figure, panels = plt.subplots(
        1,
        len(results),
        figsize=(3.4 * sum(widths), 4.1),
        layout="constrained",
        squeeze=False,
        width_ratios=widths,
    )
    figure.get_layout_engine().set(w_pad=0.1, h_pad=0.1)
    for panel, (name, sdf, section, to_axis) in zip(panels[0], results):
        section.draw(panel, sdf)
        band = [0, 0.022 * max(section.half_width, section.half_height)]
        panel.contourf(to_axis, levels=band, extent=section.extent, colors=DARK_BLUE, zorder=1.7)
        rays = section.trace(sdf, 72)
        ends = section.locate(torch.stack([rays.seeds, rays.positions], dim=1))
        panel.add_collection(LineCollection(ends, colors=MUTED, linewidths=0.6))
        panel.scatter(*ends[:, 1].T, s=11, color=ORANGE, linewidths=0, zorder=3)
        panel.set_title(name.capitalize())
    panels[0, 0].plot([], [], color=DARK_BLUE, linewidth=3, label="known medial axis")
    panels[0, 0].plot([], [], color=MUTED, linewidth=0.8, label="ray")
    panels[0, 0].scatter([], [], s=20, color=ORANGE, label="sign flip of the neural SDF")
    figure.legend(loc="outside lower center", ncols=3, frameon=False)
    return figure
