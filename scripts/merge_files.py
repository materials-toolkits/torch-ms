"""Build all.hdf5, the one file of each dataset published in several files.

What the other files held becomes a property of the structures, which a
pipeline of torchms.data.selection gives back (DatasetAlias.given_by):

* Merge, for StandardSplit and CoreMofVariant: the files (train, val and test
  of mp-20, asr and fsr of core-mof) are written one after the other in
  all.hdf5, each structure with the property "split" or "variant", the
  position of its file in DatasetAlias.files;
* Mark, for Unique: unique.hdf5 is some of the structures of all.hdf5, in
  their order; all.hdf5 is copied with the property "unique", 1 for them.

The new file is then checked against each file, every field of every
structure. Run inside the project environment:

    uv run python scripts/merge_files.py datasets
    uv run python scripts/merge_files.py datasets --only core-mof lematerial

The files are written to <destination>/<name>/all.hdf5, to be uploaded next to
the others.
"""

import argparse
import dataclasses
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch

from torchms.data.batching import Structures
from torchms.data.datasets import DATASETS, DatasetAlias
from torchms.data.hdf5 import PROPERTIES_GROUP, HDF5Dataset
from torchms.data.selection import CoreMofVariant

# structures read at once: alex-mp-20 has 675,204
CHUNK = 50_000
# the property written by Merge, by what reads it (alias.given_by)
PROPERTY = {"StandardSplit": "split", "CoreMofVariant": "variant"}
# the property written by Mark
UNIQUE = "unique"
# difference of a float32 label of unique.hdf5 and of all.hdf5 which is the
# rounding of a label computed again, a few units of its last place: 2.4e-7
# eV/atom at most in oqmd, 9 energies above the hull and 7 formation energies
ATOL, RTOL = 1e-6, 1e-6


@dataclass(frozen=True)
class Merge:
    """The files of a published dataset, one after the other in all.hdf5.

    Attributes:
        name: Name of the dataset, see torchms.data.datasets.
        destination: The merged file.
    """

    name: str
    destination: Path

    @property
    def alias(self) -> DatasetAlias:
        """The dataset, in the registry."""
        return DATASETS[self.name]

    @property
    def property(self) -> str:
        """The property of the position of the file of each structure."""
        return PROPERTY[self.alias.given_by]

    def parts(self) -> list[HDF5Dataset]:
        """The files of the dataset, downloaded, in the order of their value."""
        return [
            HDF5Dataset.from_hub(self.alias.repo_id, f"{file}.hdf5")
            for file in self.alias.files
        ]

    def chunks(self) -> Iterator[Structures]:
        """The structures of the files, in their order, with their position."""
        for value, part in enumerate(self.parts()):
            for start in range(0, len(part), CHUNK):
                structures = part[start : start + CHUNK]
                position = torch.full_like(
                    structures.num_atoms, value, dtype=torch.float32
                )

                yield dataclasses.replace(
                    structures,
                    properties={**structures.properties, self.property: position},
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
                where = f"{self.name}/{self.alias.files[value]}"

                with h5py.File(part.hdf5_file, "r") as source:
                    names = Merge.names(source)
                    num_atoms = np.asarray(source["num_atoms"])
                    n_struct, n_atoms = len(num_atoms), int(num_atoms.sum())
                    Merge.check(n_struct != n_atoms, f"{where}: one atom per structure")

                    # a file without pbc holds crystals: the merged file says it
                    added = {f"{PROPERTIES_GROUP}/{self.property}"} | ({"pbc"} - names)
                    added |= Merge.absent(
                        merged, names, slice(structures, structures + n_struct)
                    )
                    Merge.check(
                        merged_names == names | added,
                        f"{where}: datasets {sorted(merged_names ^ (names | added))}",
                    )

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

                    position = merged[f"{PROPERTIES_GROUP}/{self.property}"]
                    Merge.check(
                        bool(
                            (
                                position[structures : structures + n_struct] == value
                            ).all()
                        ),
                        f"{where}: {self.property} is not {value}",
                    )

                structures += n_struct
                atoms += n_atoms

            Merge.check(
                len(merged["num_atoms"]) == structures,
                f"{self.name}: {len(merged['num_atoms'])} != {structures} structures",
            )

        return structures

    @staticmethod
    def absent(merged: h5py.File, names: set[str], rows: slice) -> set[str]:
        """Properties of the other files which a file has not, NaN for its rows.

        The properties of ncr of core-mof-2024, which comes from no table.

        Args:
            merged: The merged file.
            names: The datasets of the file.
            rows: The rows of its structures in the merged file.
        """
        found = set()
        for name in Merge.names(merged) - names:
            if not name.startswith(f"{PROPERTIES_GROUP}/"):
                continue

            # one which is not NaN is left out: the caller says it is extra
            if np.isnan(np.asarray(merged[name][rows])).all():
                found.add(name)

        return found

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


@dataclass(frozen=True)
class Mark:
    """The unique file of a published dataset, marked in its all.hdf5.

    unique.hdf5 was written from the same rows as all.hdf5, with a mask: its
    structures are a subsequence of the ones of all.hdf5, with the same
    fields. They are found by a key per structure, then compared field by
    field.

    Attributes:
        name: Name of the dataset, see torchms.data.datasets.
        destination: The marked copy of all.hdf5.
    """

    name: str
    destination: Path

    @property
    def alias(self) -> DatasetAlias:
        """The dataset, in the registry."""
        return DATASETS[self.name]

    def sources(self) -> tuple[Path, Path]:
        """all.hdf5 and unique.hdf5 of the dataset, downloaded."""
        return tuple(  # type: ignore[return-value]
            Path(HDF5Dataset.from_hub(self.alias.repo_id, f"{file}.hdf5").hdf5_file)
            for file in ("all", UNIQUE)
        )

    @staticmethod
    def mix(values: np.ndarray) -> np.ndarray:
        """splitmix64 of 64-bit integers: a well spread hash of each one."""
        values = values.astype(np.uint64)
        with np.errstate(over="ignore"):
            values = values + np.uint64(0x9E3779B97F4A7C15)
            values = (values ^ (values >> np.uint64(30))) * np.uint64(
                0xBF58476D1CE4E5B9
            )
            values = (values ^ (values >> np.uint64(27))) * np.uint64(
                0x94D049BB133111EB
            )
        return values ^ (values >> np.uint64(31))

    @staticmethod
    def keys(data_file: h5py.File) -> np.ndarray:
        """A 64-bit key per structure: of its atoms in their order, its cell
        and its labels. Equal keys are checked to be equal structures after.
        """
        num_atoms = np.asarray(data_file["num_atoms"])
        starts = np.concatenate([[0], np.cumsum(num_atoms)[:-1]])

        # each atom, with its position in its structure
        local = np.arange(int(num_atoms.sum())) - np.repeat(starts, num_atoms)
        x = np.asarray(data_file["x"]).view(np.uint32).astype(np.uint64)
        atom = Mark.mix(np.asarray(data_file["z"]) + (local.astype(np.uint64) << 8))
        for column in range(3):
            atom = Mark.mix(atom ^ x[:, column])

        with np.errstate(over="ignore"):
            key = np.add.reduceat(atom, starts)

        lattice = np.asarray(data_file["lattice"]).reshape(len(num_atoms), 9)
        fields = [num_atoms.astype(np.uint64)]
        fields += list(lattice.view(np.uint32).astype(np.uint64).T)
        fields.append(
            np.asarray(data_file["total_energy"]).view(np.uint32).astype(np.uint64)
        )
        for field in fields:
            key = Mark.mix(key ^ field)

        return key

    @staticmethod
    def match(keys: np.ndarray, subset: np.ndarray) -> np.ndarray:
        """Rows of keys which are subset, in its order.

        Raises:
            RuntimeError: If subset is not a subsequence of keys.
        """
        found = np.empty(len(subset), dtype=np.int64)
        wanted = subset.tolist()
        position = 0
        for row, key in enumerate(keys.tolist()):
            if position < len(wanted) and key == wanted[position]:
                found[position] = row
                position += 1

        Merge.check(
            position == len(wanted),
            f"{position} of {len(wanted)} structures found in their order",
        )

        return found

    @staticmethod
    def atoms(num_atoms: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Rows of the atoms of some structures, in their order.

        >>> Mark.atoms(np.array([2, 1, 3]), np.array([0, 2]))
        array([0, 1, 3, 4, 5])
        """
        starts = np.concatenate([[0], np.cumsum(num_atoms)[:-1]])
        counts = num_atoms[rows]
        first = np.concatenate([[0], np.cumsum(counts)[:-1]])

        return np.arange(int(counts.sum())) - np.repeat(first - starts[rows], counts)

    def write(self) -> np.ndarray:
        """Copy all.hdf5 with the property "unique".

        Returns:
            Rows of all.hdf5 of the structures of unique.hdf5.
        """
        everything, unique = self.sources()

        with h5py.File(everything, "r") as source, h5py.File(unique, "r") as subset:
            Merge.check(
                f"{PROPERTIES_GROUP}/{UNIQUE}" not in Merge.names(source),
                f"{self.name}: all.hdf5 is marked already",
            )
            rows = Mark.match(Mark.keys(source), Mark.keys(subset))

        marked = np.zeros(len(h5py.File(everything, "r")["num_atoms"]), np.float32)
        marked[rows] = 1

        self.destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(everything, self.destination)
        with h5py.File(self.destination, "r+") as data_file:
            data_file.create_dataset(
                f"{PROPERTIES_GROUP}/{UNIQUE}", data=marked, maxshape=(None,)
            )

        return rows

    def verify(self, rows: np.ndarray) -> int:
        """Compare the marked file with all.hdf5 and with unique.hdf5.

        Returns:
            Number of structures marked.
        """
        everything, unique = self.sources()

        with (
            h5py.File(self.destination, "r") as marked,
            h5py.File(everything, "r") as source,
            h5py.File(unique, "r") as subset,
        ):
            names = Merge.names(source)
            added = f"{PROPERTIES_GROUP}/{UNIQUE}"
            Merge.check(
                Merge.names(marked) == names | {added},
                f"{self.name}: datasets {sorted(Merge.names(marked) ^ names)}",
            )
            Merge.check(
                Merge.names(subset) == names,
                f"{self.name}: unique.hdf5 has other datasets",
            )

            flags = np.asarray(marked[added])
            Merge.check(
                np.array_equal(np.flatnonzero(flags == 1), rows)
                and int((flags == 0).sum()) == len(flags) - len(rows),
                f"{self.name}: {UNIQUE} is not the rows found",
            )

            num_atoms = np.asarray(source["num_atoms"])
            atoms = Mark.atoms(num_atoms, rows)

            n_struct, n_atoms = len(num_atoms), int(num_atoms.sum())
            Merge.check(n_struct != n_atoms, f"{self.name}: one atom per structure")

            # batch and ptr say where the atoms are in their own file, which
            # num_atoms says too
            for name in sorted(names - {"batch", "ptr"}):
                whole = np.asarray(marked[name])
                Merge.check(
                    np.array_equal(
                        whole,
                        np.asarray(source[name]),
                        equal_nan=whole.dtype.kind == "f",
                    ),
                    f"{self.name}: {name} changed in the copy",
                )

                taken = whole[rows] if len(whole) == n_struct else whole[atoms]
                expected = np.asarray(subset[name])
                if expected.dtype.kind != "f":
                    Merge.check(
                        np.array_equal(taken, expected),
                        f"{self.name}: {name} of the unique structures differs",
                    )
                    continue

                # a label computed again for unique.hdf5 can differ by its
                # rounding: the value of all.hdf5 is kept
                Merge.check(
                    np.allclose(taken, expected, rtol=RTOL, atol=ATOL, equal_nan=True),
                    f"{self.name}: {name} of the unique structures differs",
                )
                rounded = int((~np.isclose(taken, expected, 0, 0, True)).sum())
                if rounded > 0:
                    print(f"{self.name}: {rounded} values of {name} differ by rounding")

        return len(rows)


def main() -> None:
    """Build the file of the datasets given, every one published in files."""
    built = [name for name, alias in DATASETS.items() if len(alias.files) > 0]

    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("destination", nargs="?", default="datasets")
    parser.add_argument(
        "--only", nargs="+", choices=built, help="datasets to build, all by default"
    )
    args = parser.parse_args()

    for name in built:
        if args.only and name not in args.only:
            continue

        alias = DATASETS[name]
        destination = Path(args.destination) / name / alias.FILE

        if alias.given_by == "Unique":
            mark = Mark(name, destination)
            count = mark.verify(mark.write())
            what = f"{count} of them unique"
        else:
            if alias.given_by == "CoreMofVariant":
                # the values of the property are the positions in VARIANTS
                Merge.check(
                    alias.files == CoreMofVariant.VARIANTS[: len(alias.files)],
                    f"{name}: the files are not in the order of the variants",
                )
            merge = Merge(name, destination)
            merge.write()
            count = merge.verify()
            what = f"{merge.property} from {', '.join(alias.files)}"

        with h5py.File(destination, "r") as data_file:
            total = len(data_file["num_atoms"])

        size = destination.stat().st_size / 1e6
        print(f"{name:14s} {total:8d} structures, {what}, {size:.1f} MB  {destination}")


if __name__ == "__main__":
    main()
