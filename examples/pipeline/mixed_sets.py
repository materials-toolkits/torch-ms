"""Subsets of two datasets, mixed in fixed shares in every batch of training.

    uv run python examples/pipeline/mixed_sets.py

lematerial gives two subsets: its small stable structures, split at random in
train, val and test, and its larger stable ones, all for training. mp-20
gives its published split. Every batch of training holds half small
structures of lematerial, a quarter larger ones, and a quarter of mp-20.

Both datasets are downloaded on the first run (lematerial is 5.3 million
structures), and their selections computed then kept in the cache of torchms.
--lematerial and --mp-20 take a file instead: the file of lematerial needs the
energy above the hull of its structures, the one of mp-20 the property "split".
"""

import argparse

import torch

from torchms.data import Filter, auto_loader, load_dataset
from torchms.data.loader import Branch, Keep, Output, Split, StandardSplit
from torchms.graph.transforms import AddRadiusGraph

NOBLE_GASES = (2, 10, 18, 36, 54, 86)

parser = argparse.ArgumentParser(
    description="Subsets of lematerial and mp-20, mixed in every batch."
)
parser.add_argument("--lematerial", default="lematerial", help="name or HDF5 file")
parser.add_argument("--mp-20", default="mp-20", help="name or HDF5 file")
parser.add_argument(
    "--max-atoms", type=int, default=16, help="atoms of the small structures, at most"
)
parser.add_argument("--batch-size", type=int, default=128)
parser.add_argument("--device", help="device of the batches, the GPU if there is one")
args = parser.parse_args()

# lematerial: the stable structures without noble gas, then two subsets of
# them, the small ones split 80 / 10 / 10 and the larger ones whole
stable = Filter(exclude_elements=NOBLE_GASES, max_energy_above_hull=0.1)
lematerial = Keep(
    Branch(
        Keep(
            Split(
                Output("train"),
                Output("val"),
                Output("test"),
                ratios=(0.8, 0.1, 0.1),
                seed=0,
            ),
            Filter(max_atoms=args.max_atoms),
        ),
        Keep(Output("large"), Filter(min_atoms=args.max_atoms + 1, max_atoms=64)),
    ),
    stable,
)

# mp-20: its published split
mp20 = StandardSplit(Output("train"), Output("val"), Output("test"))

# the outputs of each pipeline, each one a dataset
lemat = load_dataset(args.lematerial, select=lematerial)
mp = load_dataset(args.mp_20, select=mp20)

graphs = AddRadiusGraph(5.0)

# in every batch: half small and a quarter large structures of lematerial, a
# quarter of mp-20; the epoch ends with the first dataset which cannot fill
# its share any more
train = auto_loader(
    lemat["train"],
    lemat["large"],
    mp["train"],
    batch_size=args.batch_size,
    shares=(0.5, 0.25, 0.25),
    transform=graphs,
    shuffle=True,
    device=args.device,
)

# the datasets one after the other, each structure once
val = auto_loader(
    lemat["val"],
    mp["val"],
    batch_size=4 * args.batch_size,
    transform=graphs,
    device=args.device,
)

print(f"train: {len(train)} batches per epoch")
print(f"val: {len(val.dataset)} structures, {len(val)} batches")

# the dataset of each structure: its position in the call
structures = next(iter(train))
counts = torch.bincount(structures.source.cpu(), minlength=3).tolist()
print("first batch: " + " / ".join(str(count) for count in counts))
