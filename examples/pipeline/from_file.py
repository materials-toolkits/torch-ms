"""Loaders of an HDF5 file, from one YAML file: its pipeline and its loaders.

    uv run python examples/pipeline/from_file.py my_structures.hdf5

The configuration is train.yaml, next to this script: the dataset, selected
by its pipeline written in place (at most 64 atoms, then a random split in
train, val and test), and the loaders train and val. The selections are
computed on the first run and kept next to the HDF5 file, in
my_structures.selections.<digest>.json.

Without a file, a small file of example structures is written in a temporary
directory.
"""

import argparse
import dataclasses
import os
import tempfile
from pathlib import Path

from torchms.data import DataConfig, HDF5Dataset, Structures
from torchms.graph.transforms import AddRadiusGraph

CONFIG = Path(__file__).with_name("train.yaml")

parser = argparse.ArgumentParser(
    description="Loaders of an HDF5 file, from train.yaml."
)
parser.add_argument(
    "file", nargs="?", help="HDF5 file of structures, example structures by default"
)
parser.add_argument("--device", help="device of the batches, the GPU if there is one")
parser.add_argument("--epochs", type=int, default=2)
args = parser.parse_args()

with tempfile.TemporaryDirectory() as directory:
    file = args.file
    if file is None:
        file = os.path.join(directory, "my_structures.hdf5")
        examples = [Structures.diamond(), Structures.zincblende(), Structures.water()]
        HDF5Dataset.from_structures(file, Structures.collate(examples * 100))

    config = DataConfig.load(CONFIG)
    # the file given in place of the one of the configuration
    data = dataclasses.replace(config.datasets["data"], source=file)
    config = dataclasses.replace(config, datasets={"data": data})

    # the transform is an object, given here: the graphs of every loader
    loaders = config.make_loaders(transform=AddRadiusGraph(5.0), device=args.device)
    train, val = loaders["train"], loaders["val"]

    print(f"train: {len(train.dataset)} structures, {len(train)} batches")
    print(f"val: {len(val.dataset)} structures, {len(val)} batches")
    print(f"\n{train}\n")

    for epoch in range(args.epochs):
        n_edges = sum(int(batch.graph.num_edges.sum()) for batch in train)
        print(f"epoch {epoch}: {n_edges} edges in the graphs of train")
