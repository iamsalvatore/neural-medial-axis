# Medial axis from a neural signed distance field

[![Tests](https://github.com/iamsalvatore/neural-medial-axis/actions/workflows/tests.yml/badge.svg)](https://github.com/iamsalvatore/neural-medial-axis/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25569849.svg)](https://doi.org/10.5281/zenodo.25569849)

![A mesh, its neural SDF during training, rays traced to the sign flip, and the resulting medial axis](docs/images/extraction.gif)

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

![One ray traced through a branch until the gradient flips](docs/images/sphere_tracing.gif)

*One ray inside a branch of the tree, which is cut open lengthways. The bold arrow is $-\nabla\phi$
at the current position, and the circle shows the distance to the surface.*

**1. Neural SDF.** The network maps a point $\mathbf x$ to its signed distance $\phi(\mathbf x)$,
which is negative inside the solid. We train it on exact distances and gradients computed from the
mesh. Inside the solid, $-\nabla\phi$ points away from the closest surface point.

**2. Sphere tracing.** Each ray starts at a surface point and follows the inward direction
$\mathbf v = -\nabla\phi$ measured there. Since the closest surface is at distance $|\phi|$, the ray
can advance by $0.7\,|\phi|$ without crossing it.

**3. Sign flip.** At every step we compare the ray with the inward gradient at its current position:

$$q(\mathbf x) = \left\langle -\frac{\nabla\phi(\mathbf x)}{\lVert\nabla\phi(\mathbf x)\rVert},\ \mathbf v \right\rangle$$

While the starting point is still the closest surface point, the two directions agree and $q$ is
close to 1. When the ray crosses the medial axis, a surface on the other side becomes closer, the
gradient turns against the ray, and $q$ becomes negative. We then bisect the last step to locate
the flip.

**4. Contact test.** The distance $|\phi|$ at a flip is the radius of the largest ball that fits
inside the solid at that point. We keep the flip if this ball still touches the point where the ray
started. A ray can pass the medial axis without a flip where the two surfaces meet at a narrow
angle, and this test removes the later flip of such a ray.

**5. Skeleton.** In 3D the medial axis contains sheets as well as curves. To obtain one centre curve
per branch, we link neighbouring flips and connect every branch tip to the thickest point of the
solid, along the route with the largest radii.

## Installation

Python 3.11 or newer is required.

```bash
pip install "neural-medial-axis[visualization] @ git+https://github.com/iamsalvatore/neural-medial-axis.git"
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
medial-axis extract data/tree_mesh.ply --out results/tree --animation
```

This takes less than two minutes on an NVIDIA RTX 4090 and writes:

| File | Content |
|---|---|
| `skeleton.ply` | centre curves with the inscribed radius at every node |
| `medial_axis_points.ply` | medial axis points with their inscribed radii |
| `neural_sdf.pt` | trained network, which `--field` loads to skip training |
| `extraction.gif`, `sphere_tracing.gif` | the animations above (with `--animation`) |

The example tree was generated with [`data/make_tree.py`](data/make_tree.py). The PLY files open in
Blender and MeshLab. `medial-axis settings` prints all settings with
their defaults, and `--config` loads an edited copy.

The same extraction from Python:

```python
import trimesh
from neural_medial_axis import MedialAxisExtractor, MeshDistance

mesh = trimesh.load("data/tree_mesh.ply", force="mesh")
axis = MedialAxisExtractor().extract(MeshDistance(mesh))
axis.save("results/tree")
```

Each stage can also run on its own, for example to rebuild the skeleton with other settings without
training again:

```python
from neural_medial_axis import PipelineConfig, SkeletonConfig

extractor = MedialAxisExtractor(PipelineConfig(skeleton=SkeletonConfig(branch_reach=5.0)))
skeleton = extractor.build_skeleton(axis.sdf, axis.points)
```

The other two stages are `train_field` and `trace_axis`.

## Results

![Input mesh, medial axis points and skeleton of the tree](docs/images/overview.png)

The exact medial axis of the tree is unknown, so we compare the inscribed radii with the exact
distance to the mesh. They differ by 0.0006 on average, for a mean radius of 0.058. All axis points
lie inside the mesh, and the skeleton is one connected piece with 72 tips.

![Traced rays on a sphere, a capsule, a torus and a slab](docs/images/known_shapes.png)

For four shapes with a known medial axis, we measure how far the extracted points lie from it. All
values are percentages of the largest inscribed radius.

| Shape | Mean error (%) | 95th percentile (%) | Coverage gap (%) | Mean radius error (%) |
|---|---|---|---|---|
| Sphere | 0.05 | 0.10 | 0.00 | 0.24 |
| Capsule | 0.08 | 0.21 | 0.03 | 0.44 |
| Torus | 0.10 | 0.19 | 0.08 | 0.63 |
| Slab | 0.23 | 0.88 | 1.63 | 0.07 |

The coverage gap is the largest distance from the known axis to the nearest extracted point. For the
slab it covers the central sheet. `medial-axis verify data/tree_mesh.ply` repeats all
measurements, and [`docs/metrics.json`](docs/metrics.json) holds the full results.

## Limitations

The skeleton has no loops, which leaves a ring open at one place. Where a cross-section has corners,
the medial axis also has branches that run into them. These branches are only partly recovered,
because the gradient there turns by 90 degrees or less and $q$ does not become clearly negative.

## Code structure

```
src/neural_medial_axis/
├── cli.py            command line
├── config.py         validated settings, with defaults in default.toml
├── pipeline.py       the extraction from mesh to skeleton
├── export.py         PLY files
├── core/             device, mesh distance, neural SDF, training, sphere tracing, skeleton
├── evaluation/       known shapes, accuracy measurements
└── visualization/    figures and animation
```

## Tests and contributions

The unit tests compare the results with shapes whose medial axis is known. To run them, clone the repository and
enter:

```bash
pip install -e ".[visualization,dev]"
pytest
```

Please [open an issue](https://github.com/iamsalvatore/neural-medial-axis/issues) for questions and problems.
[CONTRIBUTING.md](CONTRIBUTING.md) explains how to change the code, and [CHANGELOG.md](CHANGELOG.md)
lists the changes in each version.

## Citation

If you use this code, or build on it, please cite this repository:

```bibtex
@software{esposito2026neuralmedialaxis,
  author    = {Esposito, Salvatore},
  title     = {Medial axis from a neural signed distance field},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25569849},
  url       = {https://github.com/iamsalvatore/neural-medial-axis}
}
```

## License

The code is released under the [Apache License 2.0](LICENSE). If you redistribute it, changed or
unchanged, keep the copyright notices and the [NOTICE](NOTICE) file, which names this repository as
the source, and mark the files you changed.
