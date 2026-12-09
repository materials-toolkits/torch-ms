"""Subsets of datasets, the parts a Keep gives, and a split of what it kept."""

import dataclasses

import pytest
import torch
from helpers.loaders import Loaders
from torch.utils.data import DataLoader

from torchms.data import (
    Filter,
    HDF5Dataset,
    InMemoryDataset,
    Structures,
    LoaderSet,
    Source,
    auto_loader,
)
from torchms.data import hdf5 as hdf5_module
from torchms.data.loader.config import dataset_size
from torchms.data.loader import Keep, Output, Part, Split

N = 40


@pytest.fixture
def structures() -> Structures:
    """Crystals and molecules of different sizes, numbered by a property."""
    generator = torch.Generator().manual_seed(0)
    elements = []

    for i in range(N):
        n_atoms = 1 + i % 7
        x = torch.rand(n_atoms, 3, generator=generator)
        z = torch.randint(1, 20, (n_atoms,), generator=generator)

        if i % 3 == 0:
            elements.append(Structures.molecule(4.0 * x, z))
        else:
            lattice = 4.0 * torch.eye(3) + torch.rand(3, 3, generator=generator)
            elements.append(Structures(lattice=lattice[None], x=x, z=z))

    batch = Structures.collate(elements)
    number = torch.arange(N, dtype=torch.float32)
    energy = -number.clone()
    energy[5] = torch.nan

    return dataclasses.replace(
        batch, total_energy=energy, properties={"number": number, "odd": number % 2}
    )


@pytest.fixture
def hdf5(tmp_path, structures) -> HDF5Dataset:
    file = tmp_path / "structures.hdf5"
    HDF5Dataset.from_structures(file, structures)

    return HDF5Dataset(file)


@pytest.fixture(params=["file", "memory"])
def dataset(request, hdf5, structures):
    return hdf5 if request.param == "file" else InMemoryDataset(structures)


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


def assert_same(a: Structures, b: Structures):
    assert torch.equal(a.num_atoms, b.num_atoms)
    assert torch.equal(a.x, b.x) and torch.equal(a.z, b.z)
    assert torch.equal(a.lattice, b.lattice) and torch.equal(a.pbc, b.pbc)
    assert numbers(a) == numbers(b)


class TestSubset:
    def test_structures_of_a_subset(self, dataset):
        index = [7, 2, 39, 2, 11]
        subset = dataset.subset(index)

        assert type(subset) is type(dataset) and len(subset) == 5
        assert numbers(subset[:]) == index
        assert_same(subset[:], dataset[index])
        # indexed as a dataset: from the end, slices, any order
        assert numbers(subset[-1]) == [11]
        assert numbers(subset[1:3]) == [2, 39]
        assert numbers(subset[[4, 0]]) == [11, 7]
        assert numbers(subset[torch.tensor([3])]) == [2]

    def test_subset_of_a_subset(self, dataset):
        subset = dataset.subset(torch.arange(10, 30)).subset([19, 0, 5])

        assert numbers(subset[:]) == [29, 10, 15]

    @pytest.mark.parametrize(
        "index",
        [
            list(range(5, 25)),  # consecutive rows: one block of the file
            [24, 5, 9, 9, 23, 6],  # close to each other, any order, one twice
            [0, 39],  # far from each other
            [],
        ],
    )
    def test_rows_read_as_a_block(self, hdf5, structures, index):
        expected = structures.select(torch.tensor(index, dtype=torch.int64))

        assert numbers(hdf5[index]) == index
        assert_same(hdf5[index], expected)
        assert_same(hdf5.subset(index)[:], expected)

    def test_rows_read_by_windows(self, hdf5, structures, monkeypatch):
        """Windows of 8 rows, each read as a block, whole or row by row."""
        monkeypatch.setattr(hdf5_module, "READ_WINDOW", 8)
        monkeypatch.setattr(hdf5_module, "DENSE_BLOCK", 2)
        # by window: 0, 2, 3 a block with gaps; 8 to 11 whole; 20 and 27 far
        # apart, row by row; 39 alone. In any order, 20 twice.
        index = [9, 8, 10, 11, 20, 27, 0, 2, 39, 20, 3]
        expected = structures.select(torch.tensor(index, dtype=torch.int64))

        assert numbers(hdf5[index]) == index
        assert_same(hdf5[index], expected)

    def test_invalid_indices(self, hdf5):
        with pytest.raises(IndexError):
            hdf5.subset([N])
        with pytest.raises(IndexError):
            hdf5.subset([3]).subset([1])

    def test_the_transform_is_kept(self, dataset):
        def transform(structures):
            return dataclasses.replace(structures, band_gap=structures.total_energy)

        subset = dataset.with_transform(transform).subset([3, 4])

        assert subset[:].band_gap.tolist() == [-3.0, -4.0]

    def test_in_memory_from_a_subset_of_a_file(self, hdf5):
        subset = hdf5.subset([9, 4, 30])
        in_memory = InMemoryDataset.from_hdf5(subset)

        assert numbers(in_memory.structures) == [9, 4, 30]
        assert_same(in_memory.structures, hdf5[[9, 4, 30]])
        # the whole file is still read whole
        assert len(InMemoryDataset.from_hdf5(hdf5)) == N

    def test_size_of_a_subset(self, hdf5):
        subset = hdf5.subset(torch.arange(0, N, 2))

        assert dataset_size(subset) < dataset_size(hdf5)
        assert dataset_size(subset) == dataset_size(InMemoryDataset.from_hdf5(subset))

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_dataloader(self, hdf5, num_workers):
        index = list(range(3, 33, 3))
        loader = DataLoader(hdf5.subset(index), batch_size=4, num_workers=num_workers)

        assert [numbers(batch) for batch in loader] == [
            index[0:4],
            index[4:8],
            index[8:10],
        ]

    @pytest.mark.parametrize("storage", ["file", "memory"])
    def test_auto_loader(self, hdf5, storage):
        index = list(range(0, N, 4))
        subset = hdf5.subset(index)
        source = subset if storage == "file" else InMemoryDataset.from_hdf5(subset)

        loader = Loaders.one(source, batch_size=4, device="cpu")
        seen = [n for batch in loader for n in numbers(batch)]

        assert len(loader) == 3 and sorted(seen) == index


class TestPart:
    def test_auto_loader_of_a_part(self, hdf5):
        keep = Keep(Output("a"), Filter(known=("total_energy",)))
        loader = auto_loader(
            Source(hdf5.hdf5_file, keep, name="data"),
            LoaderSet(4, parts=["data/a"]),
            device="cpu",
        )

        assert sorted(n for batch in loader for n in numbers(batch)) == [
            n for n in range(N) if n != 5
        ]

    def test_a_part_and_a_file(self, hdf5):
        keep = Keep(Output("a"), Filter(maximum={"number": 2}))
        part = hdf5.subset(keep.select(hdf5, cache=False)["a"])
        loader = auto_loader(
            [Source(part, name="a"), hdf5.hdf5_file], LoaderSet(4), device="cpu"
        )

        assert len(loader.dataset) == 3 + N


STORAGES = [
    "file",
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available"
        ),
    ),
]


def stored(hdf5: HDF5Dataset, storage: str):
    """The dataset in its file, or in memory on a device."""
    return hdf5 if storage == "file" else InMemoryDataset.from_hdf5(hdf5, storage)


def place(dataset) -> tuple[type, str]:
    """What a dataset is and where: it must not change when it is filtered."""
    if isinstance(dataset, HDF5Dataset):
        return HDF5Dataset, dataset.hdf5_file

    return type(dataset), str(dataset.device())


CONDITIONS = {
    "atoms": Filter(min_atoms=2, max_atoms=5),
    "elements": Filter(elements=tuple(range(1, 15))),
    "exclude": Filter(exclude_elements=(3, 7, 11)),
    "crystals": Filter(periodic=True),
    "molecules": Filter(periodic=False),
    "labels": Filter(maximum={"total_energy": -10.0}, known=("total_energy",)),
    "properties": Filter(equal={"odd": 1}, minimum={"number": 7}),
    "nothing kept": Filter(max_energy_above_hull=0.0),
}


def kept(dataset, condition: Filter):
    """The part of a dataset a Keep of the condition gives."""
    keep = Keep(Output("kept"), condition)

    return dataset.subset(keep.select(dataset, cache=False)["kept"])


class TestSameEverywhere:
    """A Keep keeps the same structures of a dataset wherever it is, and leaves it there."""

    @pytest.mark.parametrize("storage", STORAGES)
    @pytest.mark.parametrize("name", list(CONDITIONS))
    def test_keep(self, hdf5, structures, storage, name):
        condition = CONDITIONS[name]
        dataset = stored(hdf5, storage)

        part = kept(dataset, condition)

        # the structures which pass the condition
        expected = condition(structures).nonzero().squeeze(1).tolist()
        assert numbers(part[:]) == expected
        assert 0 < len(expected) < N or name == "nothing kept"
        # where it was, and what it was
        assert place(part) == place(dataset)
        assert part[:].device() == dataset[:].device()
        assert_same(part[:].to("cpu"), hdf5.subset(expected)[:])

    @pytest.mark.parametrize("storage", STORAGES)
    def test_subset_and_split(self, hdf5, storage):
        dataset = stored(hdf5, storage)

        subset = dataset.subset([5, 1, 30])
        assert place(subset) == place(dataset) and numbers(subset[:]) == [5, 1, 30]

        # a split of what a Keep kept: indices of the part
        crystals = kept(dataset, Filter(periodic=True))
        expected = kept(hdf5, Filter(periodic=True))
        split = Split(Part(Output("a"), 0.6), Part(Output("b"), 0.4), seed=1)
        selections = split.select(expected, cache=False)

        for name in selections.names():
            part = crystals.subset(selections[name])
            assert place(part) == place(dataset)
            assert numbers(part[:]) == numbers(expected.subset(selections[name])[:])

    @pytest.mark.parametrize("storage", STORAGES)
    def test_auto_loader(self, hdf5, storage):
        """The loader gives the structures a Keep kept, on the device asked."""
        dataset = stored(hdf5, storage)
        device = "cuda" if storage == "cuda" else "cpu"
        condition = Filter(equal={"odd": 0}, max_atoms=5)

        part = kept(dataset, condition)
        loader = Loaders.one(part, batch_size=4, device=device)
        batches = list(loader)

        assert sorted(n for batch in batches for n in numbers(batch)) == numbers(
            kept(hdf5, condition)[:]
        )
        assert all(batch.device().type == device for batch in batches)
        # the dataset given is not moved by the loader either
        assert place(dataset) == place(stored(hdf5, storage))
