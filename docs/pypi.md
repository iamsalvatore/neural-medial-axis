# Extracting the Medial Axis by Sphere Tracing Neural Signed Distance Fields

[![Tests](https://github.com/iamsalvatore/neural-medial-axis/actions/workflows/tests.yml/badge.svg)](https://github.com/iamsalvatore/neural-medial-axis/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25569849.svg)](https://doi.org/10.5281/zenodo.25569849)

![A mesh, its neural SDF during training, rays traced to the sign flip, and the resulting medial axis](https://raw.githubusercontent.com/iamsalvatore/neural-medial-axis/main/docs/images/extraction.gif)

The medial axis of a solid is the set of interior points that have two or more closest points on
the surface, such as the centre line of a branch. We train a neural network to represent the signed
distance field (SDF) of a mesh, sphere trace rays inward from the surface through this field, and
place the medial axis where the gradient of the field flips sign along a ray.

## When to use it

Use it if you need the medial axis itself, with the inscribed radius at every point: to measure the
thickness of a shape or to describe its form. The points do not lie on a grid, so their accuracy is not
limited by a voxel size.

If you only need the centre lines of a branching shape, use
[mesh-skeleton](https://github.com/iamsalvatore/mesh-skeleton). It takes seconds on a processor and
needs no training, but its result has no sheets.

## How it works

1. **Neural SDF.** We train a network to give, for any point, its distance to the surface and whether it
   lies inside. It learns from exact distances and gradients computed from the mesh.
2. **Sphere tracing.** Each ray starts on the surface and moves inward. Its step is a fraction of the
   distance to the closest surface, so it cannot cross the surface.
3. **Sign flip.** When the ray crosses the medial axis, a surface on the other side becomes closer, and
   the gradient turns against the ray. We bisect the last step to find this place.
4. **Contact test.** We keep the point if the largest ball around it still touches the start of the ray.
5. **Skeleton.** We link neighbouring points and connect every branch tip to the thickest point.

The [README on GitHub](https://github.com/iamsalvatore/neural-medial-axis#how-it-works) gives the formulas.

## Installation

Python 3.11 or newer is required.

```bash
pip install "neural-medial-axis[visualization]"
```

The `visualization` extra adds the figures and animations.

The package runs on any GPU that PyTorch supports and picks it automatically. `--device` overrides
the choice.

| Hardware | PyTorch to install | `--device` |
|---|---|---|
| NVIDIA | default | `cuda` |
| AMD, on Linux | [ROCm build](https://pytorch.org/get-started/locally/), before this package | `cuda` |
| Apple silicon | default | `mps` |
| No GPU (much slower) | default | `cpu` |

We have run it on an NVIDIA GPU and on a processor. AMD and Apple GPUs have not been tested yet.

## Usage

```bash
medial-axis extract mesh.ply --out results --animation
```

The [example tree](https://github.com/iamsalvatore/neural-medial-axis/blob/main/data/tree_mesh.ply), with 14,000 triangles, takes less than two minutes on an NVIDIA RTX 4090. The
command writes:

| File | Content |
|---|---|
| `skeleton.ply` | centre curves with the inscribed radius at every node |
| `medial_axis_points.ply` | medial axis points with their inscribed radii |
| `neural_sdf.pt` | trained network, which `--field` loads to skip training |
| `extraction.gif`, `sphere_tracing.gif` | the animations above (with `--animation`) |

The PLY files open in Blender and MeshLab. `medial-axis settings` prints all settings with
their defaults, and `--config` loads an edited copy.

The same extraction from Python:

```python
import trimesh
from neural_medial_axis import MedialAxisExtractor, MeshDistance

mesh = trimesh.load("mesh.ply", force="mesh")
axis = MedialAxisExtractor().extract(MeshDistance(mesh))
axis.save("results")
```

## Results

For four shapes with a known medial axis, we measure how far the extracted points lie from it. All
values are percentages of the largest inscribed radius.

| Shape | Mean error (%) | 95th percentile (%) | Coverage gap (%) | Mean radius error (%) |
|---|---|---|---|---|
| Sphere | 0.05 | 0.10 | 0.00 | 0.24 |
| Capsule | 0.08 | 0.21 | 0.03 | 0.44 |
| Torus | 0.10 | 0.19 | 0.08 | 0.62 |
| Slab | 0.23 | 0.92 | 1.64 | 0.07 |

The coverage gap is the largest distance from the known axis to the nearest extracted point. For the
slab it covers the central sheet. `medial-axis verify mesh.ply` repeats all
measurements, and [`docs/metrics.json`](https://github.com/iamsalvatore/neural-medial-axis/blob/main/docs/metrics.json) holds the full results.

## Citation

If you use this code, or build on it, please cite this repository:

```bibtex
@software{esposito2026neuralmedialaxis,
  author    = {Esposito, Salvatore},
  title     = {Extracting the Medial Axis by Sphere Tracing Neural Signed Distance Fields},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25569849},
  url       = {https://github.com/iamsalvatore/neural-medial-axis}
}
```

## License

[Apache License 2.0](https://github.com/iamsalvatore/neural-medial-axis/blob/main/LICENSE)
