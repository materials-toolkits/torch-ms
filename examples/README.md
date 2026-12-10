# Examples

Scripts which run as they are, with `uv run python examples/<topic>/<example>.py`. Each one
is run by `tests/test_examples.py`.

| Example | Shows |
|---|---|
| [`pipeline/from_file.py`](pipeline/from_file.py) | the loaders of an HDF5 file from one YAML file, [`train.yaml`](pipeline/train.yaml): the dataset, its pipeline written in place, and the loaders, read by `DataConfig` |
| [`pipeline/joined.py`](pipeline/joined.py) | two datasets together half of every batch, a third the other half, from [`joined.yaml`](pipeline/joined.yaml): a pipeline on two files with `BySource`, its outputs `train` joined by name |
| [`pipeline/mixed_sets.py`](pipeline/mixed_sets.py) | subsets of two published datasets, lematerial and mp-20, mixed in fixed shares in every batch of training with the `shares` of `auto_loader` |
