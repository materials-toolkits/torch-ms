# Benchmarks

Scripts which measure the speed of torchms on your machine and your data, with
`uv run python benchmarks/<script>.py`. Each one prints its tables in Markdown; `--help` gives
its options.

| Script | Measures |
|---|---|
| [`auto.py`](auto.py) | `auto_loader` against each place of the dataset (GPU, RAM, file), and a plain `DataLoader` |
| [`pipeline.py`](pipeline.py) | the loaders of a filtered and split dataset: a pipeline of torchms against filtering by hand, both with `auto_loader` |
| [`graph_gpu.py`](graph_gpu.py) | the size of the batches on a GPU, the operations of a call, `torch.compile` |

```bash
uv run python benchmarks/auto.py mp-20
uv run python benchmarks/pipeline.py --sample 100000 --output pipeline.md  # lematerial by default
uv run python benchmarks/graph_gpu.py datasets/lematerial/unique.hdf5 --sample 1000000
```

What the loader chooses, and why, is in [Loader and graph construction](../docs/design/loader.md).
