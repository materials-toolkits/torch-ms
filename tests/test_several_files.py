"""Datasets of several files: one pipeline, BySource, and outputs joined by name."""

import dataclasses
import os

import pytest
import torch

from torchms.cache import cache_directory
from torchms.data import (
    Filter,
    HDF5Dataset,
    InMemoryDataset,
    LoaderConfig,
    Structures,
    auto_loader,
    load_dataset,
)
from torchms.data.loader import (
    Branch,
    BySource,
    Case,
    Keep,
    Output,
    Selections,
    Split,
)

N = 20


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    """The selections of a dataset of several files go to the cache of torchms."""
    monkeypatch.setenv("TORCHMS_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def files(tmp_path) -> tuple[str, str, str]:
    """N crystals numbered 0 to N with a "split", N molecules from 100 with a
    "homo", N crystals from 200: three files of different properties."""
    paths = []
    for name, structure, first, prop in (
        ("crystals", Structures.diamond(), 0, "split"),
        ("molecules", Structures.water(), 100, "homo"),
        ("others", Structures.zincblende(), 200, "split"),
    ):
        batch = Structures.collate([structure] * N)
        numbers = torch.arange(first, first + N, dtype=torch.float32)
        batch = dataclasses.replace(
            batch, properties={"number": numbers, prop: numbers % 3}
        )
        paths.append(str(tmp_path / f"{name}.hdf5"))
        HDF5Dataset.from_structures(paths[-1], batch)

    return paths[0], paths[1], paths[2]


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


class TestDataset:
    def test_the_structures_of_every_file(self, files):
        both = load_dataset(list(files[:2]))

        assert len(both) == 2 * N
        assert both.sources == files[:2]
        assert numbers(both[:]) == list(range(N)) + list(range(100, 100 + N))
        assert both[:].source.tolist() == [0] * N + [1] * N

    def test_in_the_order_asked(self, files):
        both = load_dataset(list(files[:2]))
        batch = both[[N + 3, 1, N, 0, N + 3]]

        assert numbers(batch) == [103, 1, 100, 0, 103]
        assert batch.source.tolist() == [1, 0, 1, 0, 1]
        assert batch.num_atoms.tolist() == [3, 8, 3, 8, 3]

    def test_a_property_of_one_file_is_nan_in_the_other(self, files):
        both = load_dataset(list(files[:2]))
        batch = both[[0, N]]

        assert both.property_names() == ["number", "split", "homo"]
        assert torch.isnan(batch.properties["homo"][0])
        assert torch.isnan(batch.properties["split"][1])

    def test_a_subset_across_the_files(self, files):
        both = load_dataset(list(files[:2]))
        part = both.subset([N + 1, 2]).subset([1, 0])

        assert numbers(part[:]) == [2, 101]
        assert part.sources == both.sources
        assert part.num_atoms_total() == 8 + 3

    def test_in_memory_keeps_the_sources(self, files):
        both = load_dataset(list(files[:2]))
        memory = InMemoryDataset.from_hdf5(both.subset([1, N + 2, N + 5]))

        assert memory.sources == files[:2]
        assert memory.structures.source.tolist() == [0, 1, 1]
        assert numbers(memory.structures) == [1, 102, 105]

    def test_one_file_has_no_hdf5_file(self, files):
        with pytest.raises(ValueError, match="2 files"):
            load_dataset(
                list(files[:2])
            ).hdf5_file  # pylint: disable=expression-not-assigned

    def test_concat_takes_whole_files(self, files):
        part = HDF5Dataset(files[0]).subset([0])

        with pytest.raises(ValueError, match="whole file"):
            HDF5Dataset.concat([part, HDF5Dataset(files[1])])

    def test_arguments_of_hugging_face_with_several(self, files):
        with pytest.raises(TypeError, match="HDF5Dataset.concat"):
            load_dataset(list(files[:2]), revision="abc")


class TestBySource:
    def test_each_dataset_to_its_child(self, files):
        both = load_dataset(list(files[:2]))
        node = BySource(Case(Output("c"), files[0]), Case(Output("m"), files[1]))
        outputs = both.select(node, cache=False)

        assert numbers(outputs["c"][:]) == list(range(N))
        assert numbers(outputs["m"][:]) == list(range(100, 100 + N))

    def test_an_unknown_name(self, files):
        both = load_dataset(list(files[:2]))
        node = BySource(Case(Output("c"), "mp-20"), Case(Output("m"), files[1]))

        with pytest.raises(ValueError, match="no source"):
            both.select(node, cache=False)

    def test_a_dataset_without_child(self, files):
        both = load_dataset(list(files[:2]))

        with pytest.raises(ValueError, match="without a child"):
            both.select(BySource(Case(Output("c"), files[0])), cache=False)

    def test_values_are_names(self):
        with pytest.raises(TypeError, match="names of their datasets"):
            BySource(Case(Output("c"), 1))

    def test_saved_and_loaded(self, tmp_path):
        node = BySource(
            Case(Split(Output("a"), Output("b"), ratios=(0.5, 0.5)), "x"),
            Case(Output("a"), "y"),
        )
        node.save(tmp_path / "pipeline.yaml")

        assert type(node).load(tmp_path / "pipeline.yaml") == node


class TestJoinedAcrossFiles:
    """A and B, of two files, together half of every batch, C the other half."""

    @staticmethod
    def pipeline(files) -> BySource:
        return BySource(
            Case(Keep(Output("ab"), Filter(max_atoms=8)), files[0]),
            Case(Output("ab"), files[1]),
        )

    def test_one_output_of_both_files(self, files):
        outputs = load_dataset(list(files[:2]), select=self.pipeline(files))

        assert len(outputs["ab"]) == 2 * N
        assert sorted(numbers(outputs["ab"][:])) == list(range(N)) + list(
            range(100, 100 + N)
        )

    def test_the_file_of_the_selections(self, files):
        both = load_dataset(list(files[:2]))
        both.select(self.pipeline(files))

        file = Selections.default_file(both, self.pipeline(files).digest())
        assert os.path.exists(file)
        relative = os.path.relpath(file, cache_directory()).split(os.sep)
        assert relative[:2] == ["selections", "union"]

        # read from the file: the same, another order of the files has its own
        again = load_dataset(list(files[:2]), select=self.pipeline(files))
        assert again.indices("ab").tolist() == list(range(2 * N))
        reversed_files = load_dataset([files[1], files[0]])
        assert Selections.default_file(reversed_files, "d") != Selections.default_file(
            both, "d"
        )

    # datasets mixed in shares are held in memory together
    @pytest.mark.parametrize(
        "storage",
        [
            "ram",
            pytest.param(
                "gpu",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="needs a GPU"
                ),
            ),
        ],
    )
    def test_half_of_every_batch(self, files, storage):
        ab = load_dataset(list(files[:2]), select=self.pipeline(files))["ab"]
        config = LoaderConfig(storage, 8, 0, "device")
        device = "cuda" if storage == "gpu" else "cpu"
        loader = auto_loader(
            ab,
            files[2],
            batch_size=8,
            shares=(0.5, 0.5),
            shuffle=True,
            config=config,
            device=device,
        )

        assert loader.sources == files
        seen = set()
        for batch in loader:
            assert set(batch.source[:4].tolist()) <= {0, 1}
            assert batch.source[4:].tolist() == [2] * 4
            seen |= set(batch.source.tolist())
        assert seen == {0, 1, 2}

    def test_branch_joins_too(self, files):
        # the train of a split, and every structure of a Keep, named "train"
        pipeline = Branch(
            Split(Output("train"), Output("val"), ratios=(0.5, 0.5), seed=0),
            Keep(Output("train"), Filter(max_atoms=3)),
        )
        outputs = load_dataset(list(files[:2]), select=pipeline)

        molecules = set(range(100, 100 + N))
        assert molecules <= set(numbers(outputs["train"][:]))
