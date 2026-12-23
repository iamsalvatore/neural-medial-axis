"""Finds the part of a solid on which sphere tracing is easiest to see."""

from __future__ import annotations

import numpy as np
import torch

from ..pipeline import MedialAxis
from .section import Section, trace_sections
from .view import FrontView


def clearest_branch(axis: MedialAxis, view: FrontView, n_candidates: int = 800) -> Section:
    """Cut a branch lengthways, in a plane that faces the viewer.

    The cut then has the same outline as the branch in the front view. Among windows centred on
    medial axis points, the best one keeps most rays inside its plane and has no other branches in
    front of it or behind it.
    """
    points = axis.points
    by_radius = points.radii.argsort()
    ranks = torch.linspace(0.1, 0.75, n_candidates, device=by_radius.device) * (len(points) - 1)
    centers = points.select(by_radius[ranks.long()])
    sections = [
        view.section(center.astype(np.float64), 3.2 * radius)
        for center, radius in zip(centers.positions.cpu().numpy(), centers.radii.tolist())
    ]
    n_rays = 60
    rays = trace_sections(sections, axis.sdf, n_rays, resolution=80)
    cloud = points.thinned(30_000).positions.cpu().numpy()

    def score(index: int) -> float:
        section = sections[index]
        x, y = np.abs(section.locate(cloud)).T
        in_window = (x < section.half_width) & (y < section.half_height)
        depth = np.abs((cloud[in_window] - section.center) @ section.normal)
        unobstructed = float((depth < 0.3 * section.half_width).mean()) if len(depth) else 0.0
        return unobstructed * len(rays[index]) / n_rays

    return sections[max(range(len(sections)), key=score)]
