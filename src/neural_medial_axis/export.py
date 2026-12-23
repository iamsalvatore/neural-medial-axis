"""PLY export of axis points and skeletons, readable by Blender and MeshLab."""

from __future__ import annotations

from pathlib import Path

import numpy as np

_THIN, _THICK = np.array([106, 171, 241]), np.array([14, 61, 126])


def write_ply(
    path: str | Path, positions: np.ndarray, radii: np.ndarray, edges: np.ndarray | None = None
) -> None:
    """Write a binary PLY with a radius per vertex, coloured light (thin) to dark (thick) blue."""
    vertices = np.empty(
        len(positions),
        dtype=[
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("radius", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    vertices["x"], vertices["y"], vertices["z"] = np.asarray(positions).T
    vertices["radius"] = radii
    thickness = np.asarray(radii)[:, None] / max(np.max(radii, initial=0.0), 1e-12)
    colors = np.rint(_THIN + thickness * (_THICK - _THIN))
    vertices["red"], vertices["green"], vertices["blue"] = colors.T

    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(vertices)}"]
    header += [f"property float {name}" for name in ("x", "y", "z", "radius")]
    header += [f"property uchar {name}" for name in ("red", "green", "blue")]
    if edges is not None:
        header += [f"element edge {len(edges)}", "property int vertex1", "property int vertex2"]
    header.append("end_header")
    with open(path, "wb") as file:
        file.write(("\n".join(header) + "\n").encode("ascii"))
        file.write(vertices.tobytes())
        if edges is not None:
            file.write(np.asarray(edges, dtype="<i4").tobytes())
