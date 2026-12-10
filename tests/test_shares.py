"""auto_loader of the outputs of pipelines: one loader each, mixed in shares."""

import dataclasses
import sys
import types

import pytest
import torch

from torchms.data import (
    AutoLoader,
    CifDataset,
    HDF5Dataset,
    InMemoryDataset,
    Structures,
    auto_loader,
    load_dataset,
)
from torchms.data.loader import Node, Output, Outputs, Split
from torchms.data.loader import auto as auto_module
from torchms.data.memory import MixedDataset

N = 40


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


def train_val_test() -> Split:
    return Split(
        Output("train"), Output("val"), Output("test"), ratios=(0.5, 0.25, 0.25), seed=0
    )


def mark(structures: Structures) -> Structures:
    """A transform which leaves a trace: the numbers made negative."""
    properties = {**structures.properties, "number": -structures.properties["number"]}
    return dataclasses.replace(structures, properties=properties)


@pytest.fixture
def crystals(tmp_path) -> str:
    """A file of N crystals numbered 0 to N."""
    batch = Structures.collate([Structures.diamond()] * N)
    batch = dataclasses.replace(
        batch, properties={"number": torch.arange(N, dtype=torch.float32)}
    )
    path = str(tmp_path / "crystals.hdf5")
    HDF5Dataset.from_structures(path, batch)

    return path


@pytest.fixture
def molecules() -> InMemoryDataset:
    """N molecules in memory, numbered 100 to 100 + N."""
    batch = Structures.collate([Structures.water()] * N)
    numbers_ = torch.arange(100, 100 + N, dtype=torch.float32)

    return InMemoryDataset(dataclasses.replace(batch, properties={"number": numbers_}))


def every(loader) -> list[int]:
    return sorted(n for batch in loader for n in numbers(batch))


class TestOutputs:
    def test_each_output_is_a_dataset(self, crystals, molecules):
        for dataset in (HDF5Dataset(crystals), molecules):
            outputs = dataset.select(train_val_test(), cache=False)
            selections = train_val_test().selections(dataset, cache=False)

            assert isinstance(outputs, Outputs) and list(outputs) == [
                "train",
                "val",
                "test",
            ]
            for name in outputs:
                assert torch.equal(outputs.indices(name), selections[name])
                assert numbers(outputs[name][:]) == numbers(
                    dataset.subset(selections[name])[:]
                )

    def test_load_dataset_selects(self, crystals):
        outputs = load_dataset(crystals, select=train_val_test(), cache=False)
        expected = HDF5Dataset(crystals).select(train_val_test(), cache=False)

        assert len(load_dataset(crystals)) == N
        assert outputs.indices("val").tolist() == expected.indices("val").tolist()
        assert repr(outputs) == "Outputs(train: 20, val: 10, test: 10)"

    def test_a_pipeline_file(self, crystals, tmp_path):
        train_val_test().save(tmp_path / "pipeline.yaml")
        outputs = load_dataset(crystals, select=tmp_path / "pipeline.yaml")

        expected = train_val_test().selections(HDF5Dataset(crystals), cache=False)
        assert outputs.indices("train").tolist() == expected["train"].tolist()

    def test_an_unknown_output(self, crystals):
        outputs = load_dataset(crystals, select=train_val_test())

        with pytest.raises(KeyError, match='no output "nothing"'):
            outputs["nothing"]  # pylint: disable=pointless-statement

    def test_a_pipeline_of_another_type(self, crystals):
        with pytest.raises(TypeError, match="node or the path"):
            load_dataset(crystals, select=3)

    def test_a_published_name_with_its_revision(self, crystals, monkeypatch):
        calls = []

        def hf_hub_download(repo_id, filename, repo_type=None, **kwargs):
            calls.append((repo_id, filename, kwargs))
            return crystals

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.hf_hub_download = hf_hub_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        outputs = load_dataset("mp-20", select=train_val_test(), revision="abc123")

        assert calls == [
            ("materials-toolkits/mp-20", "all.hdf5", {"revision": "abc123"})
        ]
        assert len(outputs["train"]) == N // 2

    def test_hub_arguments_with_a_file(self, crystals):
        with pytest.raises(TypeError, match="revision"):
            load_dataset(crystals, revision="abc123")

    def test_selected_once_then_read_from_the_cache(self, crystals, monkeypatch):
        calls = []
        dispatch = Node.dispatch

        def counted(self, *args):
            calls.append(type(self).__name__)
            return dispatch(self, *args)

        monkeypatch.setattr(Node, "dispatch", counted)
        load_dataset(crystals, select=train_val_test())
        assert calls == []  # a Split reads no structure

        def computed_again(*args):
            raise AssertionError("computed again")

        monkeypatch.setattr(Split, "evaluate", computed_again)
        again = load_dataset(crystals, select=train_val_test())
        assert len(again["train"]) == N // 2


class TestLoaders:
    def test_a_loader_per_output(self, crystals):
        outputs = load_dataset(crystals, select=train_val_test())
        train = auto_loader(
            outputs["train"], batch_size=4, transform=mark, shuffle=True, device="cpu"
        )
        val = auto_loader(outputs["val"], batch_size=10, device="cpu")

        assert all(len(numbers(batch)) == 4 for batch in train)
        assert all(n <= 0 for batch in train for n in numbers(batch))
        assert [len(numbers(batch)) for batch in val] == [10]
        assert every(val) == outputs.indices("val").tolist()
        assert set(every(val)).isdisjoint(-n for n in every(train))

    def test_a_name_alone(self, crystals):
        loader = auto_loader(crystals, batch_size=8, device="cpu")

        assert isinstance(loader, AutoLoader)
        assert every(loader) == list(range(N))

    def test_several_datasets_one_after_the_other(self, crystals, molecules):
        outputs = molecules.select(train_val_test(), cache=False)
        loader = auto_loader(crystals, outputs["val"], batch_size=8, device="cpu")

        assert len(loader.dataset.sources) == 2
        assert every(loader) == list(range(N)) + sorted(
            100 + n for n in outputs.indices("val").tolist()
        )

    def test_print(self, crystals):
        loader = auto_loader(crystals, batch_size=8, device="cpu")

        assert str(loader).startswith(
            "AutoLoader: 5 batches of 8 structures, 40 structures by epoch\n"
        )
        assert str(loader.config) in str(loader)

    def test_placement_decided_at_each_call(self, crystals, monkeypatch):
        decided = []
        auto_config = auto_module.auto_config

        def recorded(n_structures, *args, **kwargs):
            decided.append(n_structures)
            return auto_config(n_structures, *args, **kwargs)

        monkeypatch.setattr(auto_module, "auto_config", recorded)
        outputs = load_dataset(crystals, select=train_val_test())
        auto_loader(outputs["train"], outputs["val"], batch_size=8, device="cpu")
        auto_loader(outputs["test"], outputs["val"], batch_size=8, device="cpu")

        # the structures of the datasets of each loader
        assert decided == [N // 2 + N // 4, N // 4 + N // 4]

    def test_no_dataset(self):
        with pytest.raises(ValueError, match="at least one dataset"):
            auto_loader(batch_size=8, device="cpu")

    def test_batch_size_is_named(self, crystals):
        with pytest.raises(TypeError):
            auto_loader(crystals, 8)  # pylint: disable=missing-kwoa

    @pytest.mark.parametrize("given", ["number", "list of datasets"])
    def test_a_source_of_another_type(self, crystals, given):
        source = {"number": 3, "list of datasets": [HDF5Dataset(crystals)]}[given]
        with pytest.raises(TypeError):
            auto_loader(source, batch_size=8, device="cpu")

    def test_a_list_of_files_is_one_dataset(self, crystals):
        loader = auto_loader([crystals, crystals], batch_size=8, device="cpu")

        assert len(loader.dataset) == 2 * N
        assert loader.sources == (crystals, crystals)

    def test_a_folder_of_cif_files(self, tmp_path):
        (tmp_path / "a.cif").write_text("data_a\n")

        with pytest.raises(TypeError, match="HDF5Dataset.from_structures"):
            auto_loader(CifDataset(tmp_path), batch_size=8, device="cpu")


class TestShares:
    def test_fractions_and_numbers(self):
        counts = MixedDataset.counts_of

        assert counts([0.25, 0.75], 8) == (2, 6)
        assert counts([2, 6], 8) == (2, 6)
        assert counts([0.33, 0.33, 0.34], 100) == (33, 33, 34)
        assert sum(counts([1 / 3, 1 / 3, 1 / 3], 10)) == 10

    @pytest.mark.parametrize(
        "shares, message",
        [
            ([2, 2], "sum to the batch size"),
            ([0.5, 0.4], "sum to 1"),
            ([0.99, 0.01], "dataset 1 has no structure"),
        ],
    )
    def test_invalid(self, shares, message):
        with pytest.raises(ValueError, match=message):
            MixedDataset.counts_of(shares, 8)

    @pytest.mark.parametrize("share", [0, -0.5, True])
    def test_not_positive(self, share):
        with pytest.raises(ValueError, match="positive"):
            MixedDataset.counts_of([share, 8], 8)

    def test_mixed_in_every_batch(self, crystals, molecules):
        split = train_val_test()
        crystal = load_dataset(crystals, select=split)
        molecule = molecules.select(split, cache=False)
        loader = auto_loader(
            crystal["train"],
            molecule["train"],
            batch_size=8,
            shares=(0.5, 0.5),
            device="cpu",
        )

        for batch in loader:
            assert batch.source.tolist() == [0] * 4 + [1] * 4
        assert every(loader) == sorted(
            crystal.indices("train").tolist()
            + [100 + n for n in molecule.indices("train").tolist()]
        )

    def test_shortest_epoch(self, crystals, molecules):
        crystal = load_dataset(crystals, select=train_val_test())
        loader = auto_loader(
            crystal["train"], molecules, batch_size=8, shares=(4, 4), device="cpu"
        )

        # an epoch ends with the 20 crystals of train: 20 of the molecules
        given = [n for n in every(loader) if n >= 100]
        assert len(given) == len(set(given)) == N // 2

    def test_one_share_per_dataset(self, crystals, molecules):
        with pytest.raises(ValueError, match="one share per dataset"):
            auto_loader(crystals, molecules, batch_size=8, shares=(8,), device="cpu")
