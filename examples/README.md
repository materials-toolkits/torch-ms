# Examples

Scripts which run as they are, with `uv run python examples/<topic>/<example>.py`. Each one
is run by `tests/test_examples.py`.

| Example | Shows |
|---|---|
| [`pipeline/from_file.py`](pipeline/from_file.py) | the loaders of an HDF5 file, its structures selected by a pipeline written in YAML, [`pipeline.yaml`](pipeline/pipeline.yaml) |
| [`pipeline/mixed_sets.py`](pipeline/mixed_sets.py) | subsets of two published datasets, lematerial and mp-20, mixed in fixed shares in every batch of training with the `shares` of `auto_loader` |
