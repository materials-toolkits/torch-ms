"""Loaders of an HDF5 file, its structures selected by a pipeline written in YAML.

    uv run python examples/pipeline_from_file/load.py my_structures.hdf5

The pipeline is pipeline.yaml, next to this script: at most 64 atoms, then a
random split in train, val and test. The selections are computed on the first
run and kept next to the HDF5 file, in my_structures.selections.<digest>.json.

Without a file, a small file of example structures is written in a temporary
directory.
"""

import argparse
import os
import tempfile
from pathlib import Path

from torchms.data import HDF5Dataset, LoaderSet, Source, Structures, auto_loader
from torchms.graph.transforms import AddRadiusGraph

PIPELINE = Path(__file__).with_name("pipeline.yaml")

parser = argparse.ArgumentParser(
    description="Loaders of an HDF5 file, selected by pipeline.yaml."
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

    # the parts of a source are "<name>/<selection>": the name is the stem of
    # the file by default, "my_structures" for my_structures.hdf5
    source = Source(file, PIPELINE, name="data")
    graphs = AddRadiusGraph(5.0)

    train, val = auto_loader(
        source,
        [
            LoaderSet(128, parts=["data/train"], transform=graphs, shuffle=True),
            LoaderSet(512, parts=["data/val"], transform=graphs),
        ],
        device=args.device,
    )

    print(f"train: {len(train.dataset)} structures, {len(train)} batches")
    print(f"val: {len(val.dataset)} structures, {len(val)} batches")
    print(f"\n{train.config}\n")

    for epoch in range(args.epochs):
        n_edges = sum(int(batch.graph.num_edges.sum()) for batch in train)
        print(f"epoch {epoch}: {n_edges} edges in the graphs of train")
