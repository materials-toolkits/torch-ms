"""Datasets mixed with a fixed number of structures of each one per batch."""

import dataclasses

import pytest
import torch

from torchms.data import (
    HDF5Dataset,
    InMemoryDataset,
    LoaderConfig,
    LoaderSet,
    Source,
    Structures,
    auto_loader,
)
from torchms.data.loader import config as loader_config
from torchms.data.loader import Keep, Output, Part, Split
from torchms.data.memory import MixedDataset
from torchms.graph.transforms import AddRadiusGraph


def numbered(structures: list[Structures], first: int) -> InMemoryDataset:
    batch = Structures.collate(structures)
    number = first + torch.arange(len(structures), dtype=torch.float32)

    return InMemoryDataset(dataclasses.replace(batch, properties={"number": number}))


@pytest.fixture
def crystals() -> InMemoryDataset:
    """10 crystals, numbered from 0."""
    return numbered([Structures.diamond(), Structures.zincblende()] * 5, 0)


@pytest.fixture
def molecules() -> InMemoryDataset:
    """47 molecules, numbered from 100."""
    return numbered([Structures.water()] * 47, 100)


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


@dataclasses.dataclass(frozen=True)
class Odd:
    """The structures of odd number: a condition of Keep."""

    def __call__(self, structures: Structures) -> torch.Tensor:
        return structures.properties["number"] % 2 == 1


def assert_shares(batch: Structures, crystals: int, molecules: int):
    """The crystals of a batch first, then its molecules."""
    periodic = batch.pbc.all(dim=1).tolist()

    assert periodic == [True] * crystals + [False] * molecules


class TestMix:
    @pytest.mark.parametrize("shuffle", [False, True])
    def test_shortest(self, crystals, molecules, shuffle):
        mixed = MixedDataset.of([crystals, molecules], [2, 3])
        batches = list(mixed.batches(5, shuffle=shuffle))

        # until the crystals run out
        assert isinstance(mixed, MixedDataset)
        assert len(batches) == 5 and mixed.epoch_size() == 25 and len(mixed) == 57
        for batch in batches:
            assert_shares(batch, 2, 3)

        seen = [n for batch in batches for n in numbers(batch)]
        assert len(set(seen)) == 25  # nothing twice
        assert sorted(n for n in seen if n < 100) == list(range(10))

    def test_longest(self, crystals, molecules):
        mixed = MixedDataset.of([crystals, molecules], [2, 3], epoch="longest")
        batches = list(mixed.batches(5, shuffle=True))

        # until every molecule has been given: 16 batches of 3
        assert len(batches) == 16 and mixed.epoch_size() == 80
        for batch in batches:
            assert_shares(batch, 2, 3)

        seen = [n for batch in batches for n in numbers(batch)]
        assert set(seen) == set(range(10)) | set(range(100, 147))
        # the crystals are gone through again, each one as often as another
        counts = torch.bincount(torch.tensor([n for n in seen if n < 100]))
        assert counts.min() >= 3 and counts.max() <= 4

    def test_without_shuffle(self, crystals, molecules):
        mixed = MixedDataset.of([crystals, molecules], [1, 2])

        assert numbers(next(iter(mixed.batches(3)))) == [0, 100, 101]
        assert numbers(list(mixed.batches(3))[1]) == [1, 102, 103]

    def test_larger_batches_hold_the_shares(self, crystals, molecules):
        mixed = MixedDataset.of([crystals, molecules], [1, 4])

        for batch in mixed.batches(10, shuffle=True):
            for part in batch.split(5):
                assert_shares(part, 1, 4)

        with pytest.raises(ValueError, match="multiple"):
            next(mixed.batches(7))

    def test_order_of_a_generator(self, crystals, molecules):
        mixed = MixedDataset.of([crystals, molecules], [2, 3])

        first = mixed.order(True, torch.Generator().manual_seed(0))
        again = mixed.order(True, torch.Generator().manual_seed(0))
        other = mixed.order(True, torch.Generator().manual_seed(1))

        assert torch.equal(first, again) and not torch.equal(first, other)

    def test_three_datasets(self, crystals, molecules):
        mixed = MixedDataset.of([molecules, crystals, molecules], [2, 1, 1])

        for batch in mixed.batches(4, shuffle=True):
            assert batch.pbc.all(dim=1).tolist() == [False, False, True, False]

    def test_invalid(self, crystals, molecules):
        with pytest.raises(ValueError, match="one count per dataset"):
            MixedDataset.of([crystals, molecules], [2])
        with pytest.raises(ValueError, match="at least one structure"):
            MixedDataset.of([crystals, molecules], [2, 0])
        with pytest.raises(ValueError, match="too small"):
            MixedDataset.of([crystals, molecules], [11, 1])
        with pytest.raises(ValueError, match="epoch"):
            MixedDataset.of([crystals, molecules], [1, 1], epoch="first")

    def test_subset_is_not_mixed(self, crystals, molecules):
        subset = MixedDataset.of([crystals, molecules], [1, 1]).subset([0, 12])

        assert type(subset) is InMemoryDataset and numbers(subset[:]) == [0, 102]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_on_gpu(self, crystals, molecules):
        mixed = MixedDataset.of([crystals.to("cuda"), molecules.to("cuda")], [2, 3])
        generator = torch.Generator().manual_seed(0)

        for batch in mixed.batches(5, shuffle=True, generator=generator):
            assert batch.device().type == "cuda"
            assert_shares(batch, 2, 3)


class TestAutoLoader:
    @pytest.fixture
    def files(self, tmp_path, crystals, molecules) -> list[str]:
        paths = []
        for name, dataset in (("crystals", crystals), ("molecules", molecules)):
            paths.append(str(tmp_path / f"{name}.hdf5"))
            HDF5Dataset.from_structures(paths[-1], dataset.structures)

        return paths

    @staticmethod
    def train_loader(files, device="cpu", **options):
        """The set of the two files, given by a LoaderSet of the options."""
        return auto_loader(files, LoaderSet(**options), device=device)

    def check(self, loader, n_batches: int):
        batches = list(loader)

        assert len(batches) == len(loader) == n_batches
        for batch in batches:
            assert_shares(batch, 2, 6)
            assert len(batch.graph.num_edges) == 8
            molecule = ~batch.pbc.all(dim=1)[batch.graph.edge_batch]
            assert (batch.graph.edge_shift[molecule] == 0).all()

        return batches

    def test_in_memory(self, files):
        loader = self.train_loader(
            files,
            batch_size=8,
            ratio={"crystals": 2, "molecules": 6},
            transform=AddRadiusGraph(2.0),
            shuffle=True,
            generator=torch.Generator().manual_seed(0),
            device="cpu",
            config=LoaderConfig("ram", 8, 0, "device"),
        )

        assert isinstance(loader.dataset, MixedDataset)
        self.check(loader, 5)

    def test_large_batches_split(self, files):
        """Graphs built on batches of 24, given by batches of 8."""
        loader = self.train_loader(
            files,
            batch_size=8,
            ratio={"crystals": 2, "molecules": 6},
            transform=AddRadiusGraph(2.0),
            shuffle=True,
            device="cpu",
            config=LoaderConfig("ram", 24, 0, "device"),
        )

        self.check(loader, 5)

    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_dataloader(self, files, num_workers):
        """Without GPU: a DataLoader, which must not draw its own order."""
        config = LoaderConfig("ram", 8, num_workers, "workers")
        loader = self.train_loader(
            files,
            batch_size=8,
            ratio={"crystals": 2, "molecules": 6},
            transform=AddRadiusGraph(2.0),
            shuffle=True,
            device="cpu",
            config=config,
        )

        first = self.check(loader, 5)
        second = self.check(loader, 5)
        seen = lambda batches: [n for batch in batches for n in numbers(batch)]
        # another order at the next epoch
        assert seen(first) != seen(second)

    def test_detected(self, files):
        loader = self.train_loader(
            files,
            batch_size=8,
            ratio={"crystals": 2, "molecules": 6},
            transform=AddRadiusGraph(2.0),
            shuffle=True,
            device="cpu",
        )

        self.check(loader, 5)

    def test_longest(self, files):
        loader = self.train_loader(
            files,
            batch_size=8,
            ratio={"crystals": 2, "molecules": 6},
            epoch="longest",
            transform=AddRadiusGraph(2.0),
            shuffle=True,
            device="cpu",
        )

        batches = self.check(loader, 8)
        seen = {n for batch in batches for n in numbers(batch)}
        assert seen == set(range(10)) | set(range(100, 147))

    def test_filter_split_then_mix(self, files):
        """Half of the crystals, half of the molecules, one crystal for three molecules."""
        sources = [
            Source(files[0], Keep(Output("odd"), Odd())),
            Source(
                files[1], Split(Part(Output("half"), 0.5), Part(Output("rest"), 0.5))
            ),
        ]
        loader = auto_loader(
            sources,
            LoaderSet(4, ratio={"crystals/odd": 1, "molecules/half": 3}, shuffle=True),
            device="cpu",
        )

        batches = list(loader)
        seen = [n for batch in batches for n in numbers(batch)]

        assert len(batches) == 5  # 5 crystals kept, 23 molecules
        assert sorted(n for n in seen if n < 100) == [1, 3, 5, 7, 9]
        assert all(
            batch.pbc.all(dim=1).tolist() == [True, False, False, False]
            for batch in batches
        )
        assert loader.dataset.sources == ("crystals/odd", "molecules/half")

    def test_invalid(self, files, monkeypatch):
        with pytest.raises(ValueError, match="sum to the batch size"):
            self.train_loader(
                files, batch_size=8, ratio={"crystals": 2, "molecules": 2}
            )

        monkeypatch.setattr(loader_config, "RAM_SHARE", 0.0)
        with pytest.raises(ValueError, match="do not fit"):
            self.train_loader(
                files, batch_size=8, ratio={"crystals": 2, "molecules": 6}
            )


class TestSources:
    """Each structure keeps the dataset it comes from, by position and by name."""

    def test_concat(self, crystals, molecules):
        together = InMemoryDataset.concat([crystals, molecules])

        assert together.structures.source.tolist() == [0] * 10 + [1] * 47
        assert together.sources == ("0", "0")

        named = InMemoryDataset.concat([crystals, molecules], ["c", "m"])
        assert named.sources == ("c", "m")
        with pytest.raises(ValueError, match="2 sources, which must have a name"):
            InMemoryDataset.concat([crystals, molecules], ["c"])

        named = InMemoryDataset(crystals.structures, sources=["crystals"])
        assert InMemoryDataset.concat([named, molecules]).sources == ("crystals", "0")

    def test_a_combined_dataset_combined_again(self, crystals, molecules):
        first = InMemoryDataset.concat(
            [
                InMemoryDataset(crystals.structures, sources=["a"]),
                InMemoryDataset(molecules.structures, sources=["b"]),
            ]
        )
        again = InMemoryDataset.concat(
            [InMemoryDataset(crystals.structures, sources=["c"]), first]
        )

        # the sources of the combined dataset come after the ones before it
        assert again.sources == ("c", "a", "b")
        assert again.structures.source.tolist() == [0] * 10 + [1] * 10 + [2] * 47

    def test_kept_by_subset_and_to(self, crystals, molecules):
        named = [
            InMemoryDataset(crystals.structures, sources=["crystals"]),
            InMemoryDataset(molecules.structures, sources=["molecules"]),
        ]
        together = InMemoryDataset.concat(named)

        subset = together.subset([12, 3])
        assert subset.sources == ("crystals", "molecules")
        assert subset.structures.source.tolist() == [1, 0]

        molecules_only = (~together.structures.pbc.all(dim=1)).nonzero().squeeze(1)
        kept = together.subset(molecules_only)
        assert kept.sources == together.sources
        assert set(kept.structures.source.tolist()) == {1}

        assert together.to("cpu").sources == together.sources

    def test_mix(self, crystals, molecules):
        named = [
            InMemoryDataset(crystals.structures, sources=["crystals"]),
            InMemoryDataset(molecules.structures, sources=["molecules"]),
        ]
        mixed = MixedDataset.of(named, [2, 3])

        assert mixed.sources == ("crystals", "molecules")
        renamed = MixedDataset.of([crystals, molecules], [2, 3], names=["c", "m"])
        assert renamed.sources == ("c", "m")
        for batch in mixed.batches(5, shuffle=True):
            assert batch.source.tolist() == [0, 0, 1, 1, 1]

        assert mixed.subset([0]).sources == mixed.sources

    def test_a_name_per_source(self, crystals, molecules):
        together = InMemoryDataset.concat([crystals, molecules])

        with pytest.raises(ValueError, match="2 datasets, which must have a name"):
            InMemoryDataset(together.structures, sources=["one"])

    def test_the_source_is_not_written_to_a_file(self, tmp_path, crystals, molecules):
        file = tmp_path / "together.hdf5"
        HDF5Dataset.from_structures(
            file, InMemoryDataset.concat([crystals, molecules]).structures
        )

        # a file is one source
        assert "source" not in HDF5Dataset(file).data_file
        assert set(HDF5Dataset(file)[:].source.tolist()) == {0}
        assert InMemoryDataset.from_hdf5(file).sources == (str(file),)

    def test_auto_loader(self, tmp_path, crystals, molecules):
        files = []
        for name, dataset in (("crystals", crystals), ("molecules", molecules)):
            files.append(str(tmp_path / f"{name}.hdf5"))
            HDF5Dataset.from_structures(files[-1], dataset.structures)

        config = LoaderConfig("ram", 8, 0, "device")
        loader = auto_loader(
            [files[0], Source(HDF5Dataset(files[1]), name="molecules")],
            LoaderSet(8, shuffle=True, config=config),
            device="cpu",
        )

        # named by the stem of a file, by the name given to a dataset
        assert loader.dataset.sources == ("crystals", "molecules")
        for batch in loader:
            crystal = batch.pbc.all(dim=1)
            assert torch.equal(batch.source == 0, crystal)
