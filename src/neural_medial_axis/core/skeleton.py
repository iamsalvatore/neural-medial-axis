"""Joins sign flips into a skeleton: connected curves along the middle of the medial axis.

In 3D the medial axis consists of curves and sheets. The skeleton is its one-dimensional core.
It is found by walking from the tip of every branch back to the thickest point of the solid,
from flip to flip, along the route with the largest inscribed radii.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from ..config import SkeletonConfig
from ..export import write_ply
from .field import DistanceField
from .tracing import AxisPoints


@dataclass(frozen=True)
class Skeleton:
    """Curves as nodes ``(N, 3)``, inscribed radii ``(N,)`` and edges ``(E, 2)``."""

    nodes: np.ndarray
    radii: np.ndarray
    edges: np.ndarray

    @property
    def degrees(self) -> np.ndarray:
        """Number of edges at each node: one at tips, three or more at junctions."""
        return np.bincount(self.edges.ravel(), minlength=len(self.nodes))

    @property
    def n_components(self) -> int:
        """Number of connected pieces."""
        return _components(self.edges, len(self.nodes)).max(initial=-1) + 1

    def save_ply(self, path: str | Path) -> None:
        """Write nodes, radii and edges as a PLY file."""
        write_ply(path, self.nodes, self.radii, self.edges)


class SkeletonBuilder:
    """Builds a :class:`Skeleton` from the sign flips of one distance field.

    The result has no loops, so a ring-shaped solid gets a curve that is open at one place.
    """

    def __init__(self, field: DistanceField, config: SkeletonConfig = SkeletonConfig()) -> None:
        self._field = field
        self._config = config

    def build(self, points: AxisPoints) -> Skeleton:
        """Return the skeleton running through ``points``."""
        if len(points) == 0:
            raise ValueError("there are no axis points to build a skeleton from")
        positions = points.positions.cpu().numpy().astype(np.float64)
        radii = points.radii.cpu().numpy().astype(np.float64)
        chosen = _spread(positions, radii, self._config.node_spacing)
        positions, radii = positions[chosen], radii[chosen]
        links = self._bridge(positions, radii, self._link(positions, radii))
        edges, roots = self._curves(positions, radii, links)
        used = np.union1d(edges, roots)
        edges = np.searchsorted(used, edges)
        nodes = self._smooth(positions[used], edges)
        return Skeleton(nodes, -self._distance(nodes), edges)

    def _link(self, positions: np.ndarray, radii: np.ndarray) -> np.ndarray:
        """Link each flip to its nearest ones, if they are close in units of their radius.

        Short links make the curves follow bends. Each one stays inside the larger inscribed ball
        of its two ends, hence inside the solid.
        """
        reach = min(3 * self._config.node_spacing, 1.0)
        count = min(self._config.neighbours + 1, len(positions))
        length, neighbour = cKDTree(positions).query(positions, k=count)
        start = np.repeat(np.arange(len(positions)), count)
        end, length = neighbour.ravel(), length.ravel()
        valid = (start != end) & (length < reach * np.maximum(radii[start], radii[end]))
        return np.stack([start[valid], end[valid]], axis=1)

    def _bridge(self, positions: np.ndarray, radii: np.ndarray, links: np.ndarray) -> np.ndarray:
        """Join pieces through the shortest straight segments that stay inside the solid."""
        tree = cKDTree(positions)
        while True:
            label = _components(links, len(positions))
            sizes = np.bincount(label)
            if len(sizes) <= 1:
                return links
            # The largest piece is left out: the others look for their own way to a neighbour.
            start = np.flatnonzero(label != sizes.argmax())
            length, end = _nearest_in_other_piece(tree, label, start)
            order = np.lexsort([length, label[start]])
            pairs = np.stack([start, end], axis=1)[order]
            pairs = pairs[_rank_in_group(label[pairs[:, 0]]) < 20]
            inside = self._segments_inside(positions[pairs[:, 0]], positions[pairs[:, 1]])
            pairs = pairs[inside]
            if len(pairs) == 0:
                return links
            links = np.vstack([links, pairs[_rank_in_group(label[pairs[:, 0]]) == 0]])

    def _curves(
        self, positions: np.ndarray, radii: np.ndarray, links: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Edges from every branch tip to the thickest flip of its piece, and those flips."""
        n = len(positions)
        length = np.linalg.norm(positions[links[:, 0]] - positions[links[:, 1]], axis=1)
        # Dividing by the squared radius makes routes through the middle of the solid cheapest.
        cost = length / np.minimum(radii[links[:, 0]], radii[links[:, 1]]) ** 2
        lengths, costs = (_symmetric(links, weight, n) for weight in (length, cost))
        label, tree = _components(links, n), cKDTree(positions)
        reach = self._config.branch_reach * radii
        edges, roots = [], []
        for piece in range(label.max(initial=-1) + 1):
            members = np.flatnonzero(label == piece)
            root = members[radii[members].argmax()]
            roots.append(root)
            remoteness = dijkstra(lengths, indices=root)
            _, previous = dijkstra(costs, indices=root, return_predecessors=True)
            covered, on_curve = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
            on_curve[root] = True
            covered[tree.query_ball_point(positions[root], reach[root])] = True
            for tip in members[np.argsort(-remoteness[members])]:
                if covered[tip]:
                    continue
                node = tip
                while not on_curve[node]:
                    on_curve[node] = True
                    covered[tree.query_ball_point(positions[node], reach[node])] = True
                    edges.append((node, previous[node]))
                    node = previous[node]
        return np.array(edges, dtype=np.int64).reshape(-1, 2), np.array(roots, dtype=np.int64)

    def _smooth(self, nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """Even out the curves while tips and junctions stay in place.

        Each step towards the mean of the two neighbours is followed by a slightly larger step
        back, which removes zigzag without shrinking bends (Taubin, 1995).
        """
        if len(edges) == 0:
            return nodes
        adjacency = _symmetric(edges, np.ones(len(edges)), len(nodes))
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        movable = (degree == 2)[:, None]
        for _ in range(self._config.smoothing_steps):
            for step in (0.5, -0.53):
                mean = adjacency @ nodes / np.maximum(degree, 1)[:, None]
                nodes = nodes + step * movable * (mean - nodes)
        return nodes

    def _segments_inside(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        t = np.linspace(0, 1, 33)[None, :, None]
        samples = (1 - t) * start[:, None] + t * end[:, None]
        return (self._distance(samples.reshape(-1, 3)).reshape(len(start), -1) < 0).all(axis=1)

    def _distance(self, points: np.ndarray) -> np.ndarray:
        query = torch.as_tensor(points, dtype=torch.float32, device=self._field.device)
        return self._field.value(query).cpu().numpy().astype(np.float64)


def _nearest_in_other_piece(
    tree: cKDTree, label: np.ndarray, queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Distance and index of the closest point with a different label, for each queried point."""
    distance, nearest = np.empty(len(queries)), np.empty(len(queries), dtype=np.int64)
    pending, count = np.arange(len(queries)), 16
    while len(pending):
        count = min(count, tree.n)
        points = queries[pending]
        lengths, neighbours = tree.query(tree.data[points], k=count, workers=-1)
        other = label[neighbours] != label[points][:, None]
        found, first = other.any(axis=1), other.argmax(axis=1)
        distance[pending[found]] = lengths[found, first[found]]
        nearest[pending[found]] = neighbours[found, first[found]]
        pending, count = pending[~found], 4 * count
    return distance, nearest


def _rank_in_group(sorted_groups: np.ndarray) -> np.ndarray:
    """Position of each entry within its run of equal values."""
    starts = np.flatnonzero(np.r_[True, sorted_groups[1:] != sorted_groups[:-1]])
    lengths = np.diff(np.r_[starts, len(sorted_groups)])
    return np.arange(len(sorted_groups)) - np.repeat(starts, lengths)


def _spread(positions: np.ndarray, radii: np.ndarray, spacing: float) -> np.ndarray:
    """Pick flips, largest radius first, at least ``spacing`` radii apart."""
    tree = cKDTree(positions)
    covered = np.zeros(len(positions), dtype=bool)
    chosen = []
    for i in np.argsort(-radii):
        if not covered[i]:
            chosen.append(i)
            covered[tree.query_ball_point(positions[i], spacing * radii[i])] = True
    return np.array(chosen, dtype=np.int64)


def _symmetric(edges: np.ndarray, weights: np.ndarray, n: int) -> csr_matrix:
    """Undirected weighted graph; repeated edges keep one weight."""
    low, high = np.sort(edges, axis=1).T
    _, first = np.unique(low * n + high, return_index=True)
    low, high, weights = low[first], high[first], weights[first]
    rows, columns = np.concatenate([low, high]), np.concatenate([high, low])
    return coo_matrix((np.tile(weights, 2), (rows, columns)), shape=(n, n)).tocsr()


def _components(edges: np.ndarray, n: int) -> np.ndarray:
    """Index of the connected piece of each of ``n`` nodes."""
    links = coo_matrix((np.ones(len(edges)), edges.reshape(-1, 2).T), shape=(n, n))
    return connected_components(links, directed=False)[1]
