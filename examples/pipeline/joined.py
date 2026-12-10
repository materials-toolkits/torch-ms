"""Two datasets together half of every batch, a third the other half, from joined.yaml.

    uv run python examples/pipeline/joined.py [directory]

The directory holds crystals.hdf5, molecules.hdf5 and others.hdf5, the names of
joined.yaml, next to this script: one pipeline on the crystals and the molecules
together, whose outputs "train" are joined, takes half of every batch of
training, and the others the other half. Without a directory, files of example
structures are written in a temporary one.

The selections of the crystals and the molecules together are kept in the cache
of torchms ($TORCHMS_CACHE), the ones of the others next to their file.
"""

import argparse
import os
import tempfile
from pathlib import Path

import torch

from torchms.data import DataConfig, HDF5Dataset, Structures

CONFIG = Path(__file__).with_name("joined.yaml")

parser = argparse.ArgumentParser(
    description="Two datasets in one share, from joined.yaml."
)
parser.add_argument(
    "directory",
    nargs="?",
    help="directory of the three files, example files by default",
)
parser.add_argument("--device", help="device of the batches, the GPU if there is one")
args = parser.parse_args()

with tempfile.TemporaryDirectory() as temporary:
    directory = args.directory
    if directory is None:
        directory = temporary
        for name, structure, count in (
            ("crystals.hdf5", Structures.diamond(), 100),
            ("molecules.hdf5", Structures.water(), 50),
            ("others.hdf5", Structures.zincblende(), 100),
        ):
            HDF5Dataset.from_structures(
                os.path.join(directory, name), [structure] * count
            )

    # the sources of joined.yaml are paths relative to the directory of the files
    config = DataConfig.load(CONFIG)
    before = os.getcwd()
    os.chdir(directory)
    try:
        loaders = config.make_loaders(device=args.device)
    finally:
        os.chdir(before)
    train, val = loaders["train"], loaders["val"]

    print(f"datasets of train: {list(train.sources)}")
    print(f"train: {len(train)} batches per epoch")
    print(f"val: {len(val.dataset)} structures, {len(val)} batches")

    # half of each batch from the crystals and the molecules together
    for batch in train:
        counts = torch.bincount(batch.source.cpu(), minlength=len(train.sources))
        print("a batch of train: " + " / ".join(str(int(n)) for n in counts))
        break
