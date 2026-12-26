# Contributing

## Questions and problems

Please [open an issue](https://github.com/iamsalvatore/medial-axis-tracing/issues) to ask a question, report a
problem or suggest a change. For a problem, include

- the command or code you ran and the full error message,
- the versions of Python and of this package (`python -c "import neural_medial_axis; print(neural_medial_axis.__version__)"`),
- the mesh, or a smaller one that shows the same problem, if you can share it.

## Changing the code

Python 3.11 or newer is required.

```bash
git clone https://github.com/iamsalvatore/medial-axis-tracing.git
cd medial-axis-tracing
pip install -e ".[visualization,dev]"
pytest
```

1. Open an issue first if the change is large, so that we can agree on the approach.
2. Add a test that fails without your change. Shapes with a known result are in `src/neural_medial_axis/evaluation/reference_shapes.py`.
3. Format the code with `black src tests` and run `pytest`.
4. Describe the change in `CHANGELOG.md` and open a pull request. GitHub runs the tests on it.

Contributions are released under the [Apache License 2.0](LICENSE).
