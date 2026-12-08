"""auto_loader: sources, each with its pipeline, and sets of loaders."""

import dataclasses
import pathlib
import sys
import types

import pytest
import torch

from torchms.data import (
    AutoLoader,
    HDF5Dataset,
    InMemoryDataset,
    LoaderSet,
    Source,
    Structures,
    auto_loader,
)
from torchms.data.loader import sources as sources_module
from torchms.data.loader import Branch, Leaf, Node, Split

N = 40


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


def train_val_test() -> Split:
    return Split(
        (0.5, 0.25, 0.25), seed=0, children=(Leaf("train"), Leaf("val"), Leaf("test"))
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
    path = str(tmp_path / "crystals.hdf5")  # the source "crystals"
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


class TestSets:
    def test_each_set_gives_its_parts(self, crystals, molecules):
        split = train_val_test()
        loaders = auto_loader(
            [Source(crystals, split), Source(molecules, split, name="molecules")],
            {
                "train": LoaderSet(
                    8, ratio={"crystals/train": 0.5, "molecules/train": 0.5}
                ),
                "val": LoaderSet(16, parts=["crystals/val", "molecules/val"]),
                "test": LoaderSet(16, parts=["crystals/test"]),
            },
            device="cpu",
        )

        selections = split.select(crystals, cache=False, device="cpu")
        expected = {
            name: selections[name].tolist() for name in ("train", "val", "test")
        }
        molecules_selections = split.select(molecules, cache=False, device="cpu")

        assert every(loaders["test"]) == expected["test"]
        assert every(loaders["val"]) == sorted(
            expected["val"] + [100 + n for n in molecules_selections["val"].tolist()]
        )
        assert every(loaders["train"]) == sorted(
            expected["train"]
            + [100 + n for n in molecules_selections["train"].tolist()]
        )

        seen = [set(every(loader)) for loader in loaders.values()]
        assert not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2])

        for batch in loaders["train"]:
            assert batch.source.tolist() == [0] * 4 + [1] * 4
        assert loaders["train"].dataset.sources == ("crystals/train", "molecules/train")
        assert loaders["val"].dataset.sources == ("crystals/val", "molecules/val")

    def test_each_set_has_its_own_settings(self, crystals):
        loaders = auto_loader(
            Source(crystals, train_val_test()),
            {
                "train": LoaderSet(
                    4, parts=["crystals/train"], transform=mark, shuffle=True
                ),
                "val": LoaderSet(10, parts=["crystals/val"]),
            },
            device="cpu",
        )

        train = [numbers(batch) for batch in loaders["train"]]
        assert all(len(batch) == 4 for batch in train)
        assert all(n <= 0 for batch in train for n in batch)
        assert [len(numbers(batch)) for batch in loaders["val"]] == [10]
        assert all(n >= 0 for batch in loaders["val"] for n in numbers(batch))

    def test_a_source_without_pipeline(self, crystals, molecules):
        loaders = auto_loader(
            [Source(crystals, train_val_test()), Source(molecules, name="molecules")],
            {
                "train": LoaderSet(8, ratio={"crystals/train": 4, "molecules": 4}),
                "val": LoaderSet(8, parts=["crystals/val"]),
            },
            device="cpu",
        )

        # an epoch ends with the 20 crystals of train: 20 of the molecules
        molecules_given = [n for n in every(loaders["train"]) if n >= 100]
        assert len(molecules_given) == len(set(molecules_given)) == N // 2
        assert max(every(loaders["val"])) < 100

    def test_leaves_of_different_names_in_a_set(self, crystals, molecules):
        half = Split((0.5, 0.5), seed=1, children=(Leaf("unique"), Leaf("rest")))
        loader = auto_loader(
            [
                Source(crystals, train_val_test(), name="a"),
                Source(molecules, half, name="b"),
            ],
            LoaderSet(8, parts=["a/train", "b/unique"]),
            device="cpu",
        )

        assert loader.dataset.sources == ("a/train", "b/unique")
        assert len(loader.dataset) == N // 2 + N // 2


class TestRatio:
    def test_fractions_and_numbers(self):
        assert LoaderSet(8, ratio={"a": 0.25, "b": 0.75}).counts() == (2, 6)
        assert LoaderSet(8, ratio={"a": 2, "b": 6}).counts() == (2, 6)
        assert LoaderSet(100, ratio={"a": 0.33, "b": 0.33, "c": 0.34}).counts() == (
            33,
            33,
            34,
        )
        assert (
            sum(LoaderSet(10, ratio={"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}).counts())
            == 10
        )

    @pytest.mark.parametrize(
        "ratio, message",
        [
            ({"a": 2, "b": 2}, "sum to the batch size"),
            ({"a": 0.5, "b": 0.4}, "sum to 1"),
            ({"a": 0.99, "b": 0.01}, '"b" has no structure'),
            ({"a": 8, "b": 0}, '"b" has no structure'),
        ],
    )
    def test_invalid(self, ratio, message):
        with pytest.raises(ValueError, match=message):
            LoaderSet(8, ratio=ratio).counts()

    def test_ratio_or_parts(self):
        with pytest.raises(ValueError, match="not both"):
            LoaderSet(8, ratio={"a": 1.0}, parts=["a"])
        with pytest.raises(ValueError, match="at least one part"):
            LoaderSet(8, parts=[])
        with pytest.raises(ValueError, match="given twice"):
            LoaderSet(8, parts=["a", "a"])
        with pytest.raises(ValueError, match="positive"):
            LoaderSet(0, parts=["a"])


class TestKeys:
    @pytest.mark.parametrize(
        "parts, error, message",
        [
            (["nothing/train"], KeyError, 'unknown source "nothing"'),
            (["crystals/nothing"], KeyError, 'no selection "nothing"'),
            (["crystals"], ValueError, "name one of its selections"),
            (["molecules/train"], ValueError, "has no pipeline"),
        ],
    )
    def test_a_wrong_part(self, crystals, molecules, parts, error, message):
        with pytest.raises(error, match=message):
            auto_loader(
                [
                    Source(crystals, train_val_test()),
                    Source(molecules, name="molecules"),
                ],
                LoaderSet(8, parts=parts),
                device="cpu",
            )

    def test_a_separator_in_a_name(self, crystals):
        with pytest.raises(ValueError, match='has no "/"'):
            auto_loader(Source(crystals, name="a/b"), LoaderSet(8), device="cpu")


class TestOverlap:
    def test_a_source_without_pipeline_in_two_sets(self, crystals):
        with pytest.raises(ValueError, match='40 structures of "a"'):
            auto_loader(
                Source(crystals, name="a"),
                {"train": LoaderSet(8), "val": LoaderSet(8)},
                device="cpu",
            )

    def test_leaves_which_overlap(self, crystals):
        branch = Branch(children=(Leaf("all"), train_val_test()))
        source = Source(crystals, branch, name="a")

        with pytest.raises(ValueError, match='"train" \\("a/all"\\) and "val"'):
            auto_loader(
                source,
                {
                    "train": LoaderSet(8, parts=["a/all"]),
                    "val": LoaderSet(8, parts=["a/val"]),
                },
                device="cpu",
            )

        # in one set, and disjoint leaves in two
        auto_loader(
            source,
            {
                "train": LoaderSet(8, parts=["a/train", "a/test"]),
                "val": LoaderSet(8, parts=["a/val"]),
            },
            device="cpu",
        )


class TestSources:
    def test_a_pipeline_file(self, crystals, tmp_path):
        train_val_test().save(tmp_path / "pipeline.yaml")
        loader = auto_loader(
            Source(crystals, str(tmp_path / "pipeline.yaml")),
            LoaderSet(8, parts=["crystals/train"]),
            device="cpu",
        )

        expected = train_val_test().select(crystals, cache=False, device="cpu")
        assert every(loader) == expected["train"].tolist()

    def test_a_published_name_with_its_revision(self, crystals, monkeypatch):
        calls = []

        def hf_hub_download(repo_id, filename, repo_type=None, **kwargs):
            calls.append((repo_id, filename, kwargs))
            return crystals

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.hf_hub_download = hf_hub_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        loader = auto_loader(
            Source("mp-20", train_val_test(), revision="abc123"),
            LoaderSet(8, parts=["mp-20/train"]),
            device="cpu",
        )

        assert calls == [
            ("materials-toolkits/mp-20", "all.hdf5", {"revision": "abc123"})
        ]
        assert len(loader.dataset) == N // 2

    def test_selected_once_then_read_from_the_cache(self, crystals, monkeypatch):
        sources = Source(crystals, train_val_test(), name="a")
        sets = {
            "train": LoaderSet(8, parts=["a/train"]),
            "val": LoaderSet(8, parts=["a/val"]),
        }

        calls = []
        dispatch = Node.dispatch

        def counted(self, *args):
            calls.append(type(self).__name__)
            return dispatch(self, *args)

        monkeypatch.setattr(Node, "dispatch", counted)
        auto_loader(sources, sets, device="cpu")
        assert calls == []  # a Split reads no structure

        def computed_again(*args):
            raise AssertionError("computed again")

        monkeypatch.setattr(Split, "evaluate", computed_again)
        again = auto_loader(sources, sets, device="cpu")
        assert len(again["train"].dataset) == N // 2

    def test_storage_is_decided_once_for_every_set(self, crystals, monkeypatch):
        decided = []
        auto_config = sources_module.auto_config

        def recorded(n_structures, *args, **kwargs):
            decided.append(n_structures)
            return auto_config(n_structures, *args, **kwargs)

        monkeypatch.setattr(sources_module, "auto_config", recorded)
        auto_loader(
            Source(crystals, train_val_test(), name="a"),
            {
                "train": LoaderSet(8, parts=["a/train"]),
                "val": LoaderSet(8, parts=["a/val"]),
                "test": LoaderSet(8, parts=["a/test"]),
            },
            device="cpu",
        )

        # the structures of every set together
        assert decided == [N]


class TestNames:
    def test_default_names(self, crystals, molecules):
        assert Source("mp-20").key() == "mp-20"
        assert Source(crystals).key() == "crystals"
        assert Source(pathlib.Path(crystals)).key() == "crystals"
        assert Source(molecules, name="mine").key() == "mine"
        with pytest.raises(ValueError, match="name it"):
            Source(molecules).key()

    def test_two_sources_of_the_same_name(self, crystals):
        with pytest.raises(ValueError, match='two sources are named "crystals"'):
            auto_loader([crystals, Source(crystals)], LoaderSet(8), device="cpu")

    @pytest.mark.parametrize("given", ["object", "list of objects", "number"])
    def test_a_dataset_object_without_source(self, molecules, given):
        sources = {
            "object": molecules,
            "list of objects": [molecules],
            "number": 3,
        }[given]
        with pytest.raises(TypeError, match=r"Source\(dataset, name=...\)"):
            auto_loader(sources, LoaderSet(8), device="cpu")

    def test_no_source(self):
        with pytest.raises(ValueError, match="at least one source"):
            auto_loader([], LoaderSet(8), device="cpu")


class TestShapes:
    def test_a_name_alone(self, crystals):
        loader = auto_loader(crystals, LoaderSet(8), device="cpu")

        assert isinstance(loader, AutoLoader)
        assert every(loader) == list(range(N))

    def test_a_source_alone(self, crystals):
        loader = auto_loader(
            Source(crystals, train_val_test()),
            LoaderSet(8, parts=["crystals/train"]),
            device="cpu",
        )

        assert len(loader.dataset) == N // 2

    def test_a_set_without_parts_takes_every_source(self, crystals, molecules):
        loader = auto_loader(
            [crystals, Source(molecules, name="molecules")], LoaderSet(8), device="cpu"
        )

        assert loader.dataset.sources == ("crystals", "molecules")
        assert every(loader) == list(range(N)) + list(range(100, 100 + N))

    def test_a_set_without_parts_and_a_pipeline(self, crystals, molecules):
        sources = [Source(crystals, train_val_test()), Source(molecules, name="m")]
        message = r"\['crystals/train', 'crystals/val', 'crystals/test', 'm'\]"
        with pytest.raises(ValueError, match=message):
            auto_loader(sources, LoaderSet(8), device="cpu")

    def test_sets_in_a_list_in_their_order(self, crystals):
        loaders = auto_loader(
            Source(crystals, train_val_test()),
            [
                LoaderSet(4, parts=["crystals/test"]),
                LoaderSet(8, parts=["crystals/train"]),
            ],
            device="cpu",
        )

        assert isinstance(loaders, list)
        assert [len(loader.dataset) for loader in loaders] == [N // 4, N // 2]

    def test_sets_in_a_dict_by_name(self, crystals):
        loaders = auto_loader(
            Source(crystals, train_val_test()),
            {"val": LoaderSet(4, parts=["crystals/val"])},
            device="cpu",
        )

        assert list(loaders) == ["val"] and len(loaders["val"].dataset) == N // 4

    def test_the_overlap_of_sets_in_a_list(self, crystals):
        with pytest.raises(ValueError, match='"set 0" \\("crystals"\\) and "set 1"'):
            auto_loader(crystals, [LoaderSet(8), LoaderSet(8)], device="cpu")

    @pytest.mark.parametrize("sets", [8, "train", [8], {"train": 8}])
    def test_sets_of_another_type(self, crystals, sets):
        with pytest.raises(TypeError, match=r"LoaderSet\(128\)"):
            auto_loader(crystals, sets, device="cpu")

    @pytest.mark.parametrize("sets", [[], {}])
    def test_no_set(self, crystals, sets):
        with pytest.raises(ValueError, match="at least one set"):
            auto_loader(crystals, sets, device="cpu")
