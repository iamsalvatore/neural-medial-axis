# Changelog

## Unreleased

- Change the title of the citation and the documentation. The DOI is the same.
- Rename the GitHub repository to `medial-axis-tracing`. The Python package keeps its name.

## 0.3.0 (23 December 2026)

- Compute exact distances in groups of triangles. Without a GPU, loading the example tree takes 4
  seconds, where it took 78.
- Remove the setting `pairs_per_batch` of `MeshDistance`, which is no longer needed.
- Explain in the README when to use this package.
- Add the unit tests, run them on GitHub, and add a contributing guide.

## 0.2.0 (23 December 2026)

- First public release: neural signed distance field, sphere tracing to the sign flip, skeleton,
  verification on shapes with a known medial axis, figures and animations.
