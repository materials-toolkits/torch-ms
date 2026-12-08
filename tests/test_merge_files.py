"""Tests of scripts/merge_files.py, which builds the one file of a dataset."""

import dataclasses
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from torchms.data import CoreMofVariant, HDF5Dataset, Structures, Unique
from torchms.data.selection import Keep, Leaf

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from merge_files import Mark, Merge  # noqa: E402  pylint: disable=wrong-import-position


def structures(n: int) -> list[Structures]:
    """n different structures: their energy is their position."""
    shapes = [Structures.diamond, Structures.water, Structures.zincblende]
    made = []
    for index in range(n):
        one = shapes[index % 3]()
        made.append(dataclasses.replace(one, total_energy=torch.tensor([float(index)])))

    return made


@pytest.fixture
def unique_files(tmp_path):
    """all.hdf5 of 10 structures, unique.hdf5 of the ones 0, 3, 4, 8."""
    every = structures(10)
    HDF5Dataset.from_structures(tmp_path / "all.hdf5", Structures.collate(every))
    kept = [every[i] for i in (0, 3, 4, 8)]
    HDF5Dataset.from_structures(tmp_path / "unique.hdf5", Structures.collate(kept))

    return tmp_path / "all.hdf5", tmp_path / "unique.hdf5"


def mark(tmp_path, monkeypatch, sources) -> Mark:
    monkeypatch.setattr(Mark, "sources", lambda self: sources)
    return Mark("lematerial", tmp_path / "out" / "all.hdf5")


class TestMark:
    def test_the_unique_structures_are_marked(
        self, tmp_path, monkeypatch, unique_files
    ):
        marking = mark(tmp_path, monkeypatch, unique_files)
        rows = marking.write()

        assert rows.tolist() == [0, 3, 4, 8]
        assert marking.verify(rows) == 4

        dataset = HDF5Dataset(marking.destination)
        selections = Keep(Unique(), children=(Leaf("unique"),)).select(
            dataset, cache=False, device="cpu"
        )
        assert selections["unique"].tolist() == [0, 3, 4, 8]

    def test_a_structure_which_is_not_in_all(self, tmp_path, monkeypatch, unique_files):
        changed = structures(10)
        changed[3] = dataclasses.replace(changed[3], total_energy=torch.tensor([-1.0]))
        kept = [changed[i] for i in (0, 3, 4, 8)]
        HDF5Dataset.from_structures(unique_files[1], Structures.collate(kept))

        with pytest.raises(RuntimeError, match="1 of 4 structures found"):
            mark(tmp_path, monkeypatch, unique_files).write()

    def test_another_order(self, tmp_path, monkeypatch, unique_files):
        every = structures(10)
        kept = [every[i] for i in (3, 0)]
        HDF5Dataset.from_structures(unique_files[1], Structures.collate(kept))

        with pytest.raises(RuntimeError, match="found in their order"):
            mark(tmp_path, monkeypatch, unique_files).write()

    def test_atoms_of_the_rows(self):
        num_atoms = np.array([2, 1, 3, 2])
        assert Mark.atoms(num_atoms, np.array([1, 3])).tolist() == [2, 6, 7]


class TestMerge:
    def test_the_variants_one_after_the_other(self, tmp_path, monkeypatch):
        parts = []
        for name, count in (("asr", 3), ("fsr", 2)):
            HDF5Dataset.from_structures(
                tmp_path / f"{name}.hdf5", Structures.collate(structures(count))
            )
            parts.append(HDF5Dataset(tmp_path / f"{name}.hdf5"))
        monkeypatch.setattr(Merge, "parts", lambda self: parts)

        merge = Merge("core-mof", tmp_path / "out" / "all.hdf5")
        merge.write()

        assert merge.property == "variant"
        assert merge.verify() == 5
        with h5py.File(merge.destination) as data_file:
            assert data_file["properties/variant"][:].tolist() == [0, 0, 0, 1, 1]

        dataset = HDF5Dataset(merge.destination)
        fsr = Keep(CoreMofVariant("fsr"), children=(Leaf("fsr"),))
        assert fsr.select(dataset, cache=False, device="cpu")["fsr"].tolist() == [3, 4]
