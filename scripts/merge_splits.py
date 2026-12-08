"""Merge the parts of the datasets published in parts in one file, all.hdf5.

The parts of a dataset (DatasetAlias.parts: train, val and test for mp-20) are
downloaded, written one after the other in all.hdf5, each structure with the
property "split": the position of its part. StandardSplit gives them back, see
torchms.data.selection. The merged file is then checked against each part,
every field of every structure. Run inside the project environment:

    uv run python scripts/merge_splits.py datasets
    uv run python scripts/merge_splits.py datasets --only mp-20

The files are written to <destination>/<name>/all.hdf5, to be uploaded next to
the parts.
"""

import argparse
import dataclasses
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from torchms.data import load_dataset
from torchms.data.batching import Structures
from torchms.data.datasets import DATASETS
from torchms.data.hdf5 import PROPERTIES_GROUP, HDF5Dataset

# structures read at once: alex-mp-20 has 675,204
CHUNK = 50_000
# the property which holds the part of each structure, see StandardSplit
SPLIT = "split"


@dataclass(frozen=True)
class Merge:
    """The merge of the parts of a published dataset.

    Attributes:
        name: Name of the dataset, see torchms.data.datasets.
        destination: The merged file.
    """

    name: str
    destination: Path

    def parts(self) -> list[HDF5Dataset]:
        """The parts of the dataset, downloaded, in the order of their value."""
        return [load_dataset(self.name, split) for split in DATASETS[self.name].parts]

    def chunks(self) -> Iterator[Structures]:
        """The structures of the parts, in their order, with their part."""
        for value, part in enumerate(self.parts()):
            for start in range(0, len(part), CHUNK):
                structures = part[start : start + CHUNK]
                split = torch.full_like(
                    structures.num_atoms, value, dtype=torch.float32
                )

                yield dataclasses.replace(
                    structures, properties={**structures.properties, SPLIT: split}
                )

    def write(self) -> None:
        """Write the merged file, the parts one after the other."""
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        HDF5Dataset.from_structures(self.destination, self.chunks())

    def verify(self) -> int:
        """Compare the merged file with each part, every dataset of their files.

        Returns:
            Number of structures of the merged file.
        """
        structures, atoms = 0, 0

        with h5py.File(self.destination, "r") as merged:
            merged_names = Merge.names(merged)

            for value, part in enumerate(self.parts()):
                where = f"{self.name}/{DATASETS[self.name].parts[value]}"

                with h5py.File(part.hdf5_file, "r") as source:
                    names = Merge.names(source)
                    # a file without pbc holds crystals: the merged file says it
                    added = {f"{PROPERTIES_GROUP}/{SPLIT}"} | ({"pbc"} - names)
                    Merge.check(
                        merged_names == names | added,
                        f"{where}: datasets {sorted(merged_names ^ (names | added))}",
                    )

                    num_atoms = np.asarray(source["num_atoms"])
                    n_struct, n_atoms = len(num_atoms), int(num_atoms.sum())
                    Merge.check(n_struct != n_atoms, f"{where}: one atom per structure")

                    if "pbc" not in names:
                        pbc = np.asarray(
                            merged["pbc"][structures : structures + n_struct]
                        )
                        Merge.check(bool(pbc.all()), f"{where}: not periodic")

                    # batch, stored as it was written, by chunks, is not read:
                    # a reader takes it from num_atoms
                    for name in sorted(names - {"batch"}):
                        expected = source[name][:]
                        if name == "ptr":
                            # the first atom of each structure, in the whole file
                            expected = expected + atoms
                        if len(expected) == n_struct:
                            start = structures
                        else:
                            Merge.check(
                                len(expected) == n_atoms, f"{where}: {name} rows"
                            )
                            start = atoms

                        found = merged[name][start : start + len(expected)]
                        Merge.check(
                            np.array_equal(
                                found, expected, equal_nan=expected.dtype.kind == "f"
                            ),
                            f"{where}: {name} is not the one of the part",
                        )

                    split = merged[f"{PROPERTIES_GROUP}/{SPLIT}"]
                    Merge.check(
                        bool(
                            (split[structures : structures + n_struct] == value).all()
                        ),
                        f"{where}: {SPLIT} is not {value}",
                    )

                structures += n_struct
                atoms += n_atoms

            Merge.check(
                len(merged["num_atoms"]) == structures,
                f"{self.name}: {len(merged['num_atoms'])} != {structures} structures",
            )

        return structures

    @staticmethod
    def check(condition: bool, message: str) -> None:
        """Stop the merge when a verification fails."""
        if not condition:
            raise RuntimeError(f"verification failed: {message}")

    @staticmethod
    def names(data_file: h5py.File) -> set[str]:
        """Paths of the datasets of an HDF5 file."""
        found: set[str] = set()
        data_file.visititems(
            lambda name, item: (
                found.add(name) if isinstance(item, h5py.Dataset) else None
            )
        )

        return found


def main() -> None:
    """Merge the datasets given, all the datasets published in parts by default."""
    merged = [name for name, alias in DATASETS.items() if len(alias.parts) > 0]

    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("destination", nargs="?", default="datasets")
    parser.add_argument(
        "--only", nargs="+", choices=merged, help="datasets to merge, all by default"
    )
    args = parser.parse_args()

    for name in merged:
        if args.only and name not in args.only:
            continue

        merge = Merge(name, Path(args.destination) / name / "all.hdf5")
        merge.write()
        count = merge.verify()

        size = merge.destination.stat().st_size / 1e6
        print(f"{name:12s} {count:7d} structures, {size:.1f} MB  {merge.destination}")


if __name__ == "__main__":
    main()
