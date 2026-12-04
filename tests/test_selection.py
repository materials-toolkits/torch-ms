"""Pipelines of selections: composition of indices, batches, names and the cache.

The nodes of these tests are toys, defined here: they test the pipeline, not
filters or splits of structures.
"""

import dataclasses
import json
from dataclasses import dataclass

import pytest
import torch

from torchms.data import HDF5Dataset, InMemoryDataset, LoaderConfig, Structures
from torchms.data.selection import (
    Branch,
    Filter,
    Leaf,
    Node,
    Selection,
    Selections,
)

N = 30


def numbers(structures: Structures) -> torch.Tensor:
    return structures.properties["number"].long()


@dataclass(frozen=True)
class Multiple(Filter):
    """Keep the structures whose number is a multiple of k: reads them."""

    k: int

    def mask(self, structures: Structures) -> torch.Tensor:
        return numbers(structures) % self.k == 0


@dataclass(frozen=True)
class Below(Node):
    """Numbers below a limit, then the others: two children."""

    limit: int

    def assign(self, structures):
        below = numbers(structures) < self.limit
        return torch.stack([below, ~below])


@dataclass(frozen=True)
class Parity(Node):
    """Even and odd numbers, then every structure: reads the structures."""

    def assign(self, structures):
        even = numbers(structures) % 2 == 0
        return torch.stack([even, ~even, torch.ones_like(even)])


@dataclass(frozen=True)
class Wrong(Node):
    """A mask of the wrong shape."""

    def assign(self, structures):
        n_struct = len(structures.num_atoms)
        return torch.ones(len(self.children) + 1, n_struct, dtype=torch.bool)


def config(storage: str, loader_batch_size: int = 7) -> LoaderConfig:
    """Batches of 7 structures on the CPU: several batches per node."""
    return LoaderConfig(torch.device("cpu"), storage, 1, loader_batch_size, 0, "device")


@pytest.fixture
def structures() -> Structures:
    """Structures numbered from 0 to N by a property."""
    batch = Structures.collate([Structures.diamond(), Structures.water()] * (N // 2))

    return dataclasses.replace(
        batch, properties={"number": torch.arange(N, dtype=torch.float32)}
    )


@pytest.fixture(params=["file", "ram"])
def storage(request) -> str:
    return request.param


@pytest.fixture
def dataset(storage, tmp_path, structures):
    if storage == "ram":
        return InMemoryDataset(structures)

    file = tmp_path / "structures.hdf5"
    HDF5Dataset.from_structures(file, structures)

    return HDF5Dataset(file)


def run(dataset, pipeline, storage, cache=False):
    """The selections of a pipeline, without file by default."""
    return pipeline.select(dataset, cache, config=config(storage))


def pipeline():
    """Multiples of 2 named, then cut at 15, multiples of 3 of the ones above."""
    return Multiple(
        2,
        children=(
            Branch(
                children=(
                    Leaf("even"),
                    Below(
                        15,
                        children=(Leaf("low"), Multiple(3, children=(Leaf("six"),))),
                    ),
                )
            ),
        ),
    )


class TestPipeline:
    def test_indices_are_composed_from_node_to_node(self, dataset, storage):
        selections = run(dataset, pipeline(), storage)

        assert selections.names() == ["even", "low", "six"]
        assert selections["even"].tolist() == list(range(0, N, 2))
        # the even structures are cut, not the dataset
        assert selections["low"].tolist() == [0, 2, 4, 6, 8, 10, 12, 14]
        assert selections["six"].tolist() == [18, 24]

        # the indices are the ones of the dataset, whatever the depth
        for name in selections.names():
            assert torch.equal(numbers(dataset[selections[name]]), selections[name])

    def test_a_structure_can_go_to_several_children(self, dataset, storage):
        root = Parity(children=(Leaf("even"), Leaf("odd"), Leaf("all")))
        selections = run(dataset, root, storage)

        assert selections["even"].tolist() == list(range(0, N, 2))
        assert selections["odd"].tolist() == list(range(1, N, 2))
        assert selections["all"].tolist() == list(range(N))

    def test_assign_is_given_batches_of_the_selection(self, dataset, storage):
        calls = []

        @dataclass(frozen=True)
        class Recorded(Multiple):
            def assign(self, structures):
                calls.append(numbers(structures).tolist())
                return super().assign(structures)

        root = Multiple(3, children=(Recorded(1, children=(Leaf("a"),)),))
        run(dataset, root, storage)

        # the 10 multiples of 3, in their order, by batches of 7
        assert calls == [[0, 3, 6, 9, 12, 15, 18], [21, 24, 27]]

    def test_the_transform_is_not_applied_to_the_nodes(self, dataset, storage):
        def drop_properties(structures):
            return dataclasses.replace(structures, properties={})

        transformed = dataset.with_transform(drop_properties)

        assert len(run(transformed, pipeline(), storage)["six"]) == 2

    def test_a_leaf_at_the_root_is_the_whole_dataset(self, dataset, storage):
        assert run(dataset, Leaf("all"), storage)["all"].tolist() == list(range(N))

    def test_an_empty_selection_goes_down_the_pipeline(self, dataset, storage):
        root = Multiple(1000, children=(Multiple(2, children=(Leaf("zero"),)),))
        assert run(dataset, root, storage)["zero"].tolist() == [0]

        root = Multiple(N + 1, children=(Below(15, children=(Leaf("a"), Leaf("b"))),))
        selections = run(dataset, root, storage)
        assert selections["a"].tolist() == [0] and selections["b"].tolist() == []

        # an empty selection given to a node which reads the structures
        below = Below(15, children=(Leaf("a"), Multiple(2, children=(Leaf("none"),))))
        root = Multiple(N + 1, children=(below,))
        assert run(dataset, root, storage)["none"].tolist() == []

    def test_steps_of_a_selection(self, dataset, storage):
        steps = run(dataset, pipeline(), storage).selections["six"].steps

        assert steps == (
            "Multiple(k=2)[0]",
            "Below(limit=15)[1]",
            "Multiple(k=3)[0]",
        )

    def test_routes_are_the_steps_of_the_selections(self, dataset, storage):
        root = pipeline()
        selections = run(dataset, root, storage)

        assert root.routes() == {
            name: selection.steps for name, selection in selections.selections.items()
        }

    def test_the_configuration_is_detected(self, dataset):
        selections = pipeline().select(dataset, cache=False, device="cpu")

        assert selections["six"].tolist() == [18, 24]


class TestErrors:
    def test_names_given_twice(self, dataset, storage):
        root = Branch(children=(Leaf("a"), Below(15, children=(Leaf("a"), Leaf("b")))))

        with pytest.raises(ValueError, match="several selections"):
            run(dataset, root, storage)

    def test_one_row_per_child(self, dataset, storage):
        with pytest.raises(ValueError, match=r"shape \(1, 7\)"):
            run(dataset, Wrong(children=(Leaf("a"),)), storage)

    def test_a_node_without_assign(self, dataset, storage):
        @dataclass(frozen=True)
        class Nothing(Node):
            pass

        with pytest.raises(NotImplementedError, match="Nothing must define assign"):
            run(dataset, Nothing(children=(Leaf("a"),)), storage)

    def test_a_leaf_has_a_name_and_no_children(self):
        with pytest.raises(ValueError, match="name"):
            Leaf("")
        with pytest.raises(ValueError, match="no children"):
            Leaf("a", children=(Leaf("b"),))


def computed_again(*args):
    raise AssertionError("computed again")


class TestCache:
    def test_selections_are_taken_from_the_file(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        monkeypatch.setattr(Multiple, "assign", computed_again)
        monkeypatch.setattr(Below, "assign", computed_again)
        # the dataset is not even loaded
        monkeypatch.setattr("torchms.data.selection.place", computed_again)

        again = run(dataset, pipeline(), storage, file)
        assert again["six"].tolist() == [18, 24]

    def test_only_the_changed_branch_is_computed_again(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)
        calls = []
        assign = Multiple.assign

        def counted(self, structures):
            calls.append(self.k)
            return assign(self, structures)

        monkeypatch.setattr(Multiple, "assign", counted)
        branch = pipeline().children[0]
        changed = Multiple(
            2,
            children=(
                Branch(
                    children=(*branch.children, Multiple(7, children=(Leaf("seven"),)))
                ),
            ),
        )
        selections = run(dataset, changed, storage, file)

        # the root is computed for "seven", the branch of "six" is in the file
        assert set(calls) == {2, 7}
        assert selections["seven"].tolist() == [0, 14, 28]

    def test_a_child_inserted_in_a_branch_keeps_the_others(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        monkeypatch.setattr(Below, "assign", computed_again)
        branch = pipeline().children[0]
        inserted = Multiple(
            2, children=(Branch(children=(Leaf("first"), *branch.children)),)
        )
        selections = run(dataset, inserted, storage, file)

        assert selections["first"].tolist() == list(range(0, N, 2))
        assert selections["six"].tolist() == [18, 24]

    def test_changed_nodes_are_computed_again(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        changed = Multiple(
            2,
            children=(
                Branch(
                    children=(
                        Leaf("even"),
                        Below(
                            15,
                            children=(
                                Leaf("low"),
                                Multiple(4, children=(Leaf("six"),)),
                            ),
                        ),
                    )
                ),
            ),
        )
        selections = run(dataset, changed, storage, file)

        assert selections["six"].tolist() == [16, 20, 24, 28]
        assert Selections.load(file).selections["six"].steps[-1] == "Multiple(k=4)[0]"

    def test_the_other_selections_of_the_file_are_kept(
        self, dataset, storage, tmp_path
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)
        five = run(dataset, Multiple(5, children=(Leaf("five"),)), storage, file)

        # only the selections of the pipeline are returned, the file has them all
        assert five.names() == ["five"]
        assert Selections.load(file).names() == ["even", "low", "six", "five"]

    def test_a_file_of_another_dataset(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        Selections(N + 1, {}).save(file)

        with pytest.raises(ValueError, match=f"{N + 1} structures, not {N}"):
            run(dataset, pipeline(), storage, file)

    def test_the_file_is_next_to_the_dataset_by_default(self, tmp_path, structures):
        HDF5Dataset.from_structures(tmp_path / "mp-20.hdf5", structures)
        dataset = HDF5Dataset(tmp_path / "mp-20.hdf5")

        made = pipeline().select(dataset, config=config("file"))

        assert Selections.default_file(dataset) == str(
            tmp_path / "mp-20.selections.json"
        )
        assert Selections.load(tmp_path / "mp-20.selections.json").names() == [
            "even",
            "low",
            "six",
        ]
        assert made["six"].tolist() == [18, 24]

    def test_no_file_by_default_without_a_file_of_its_own(self, dataset, storage):
        whole = dataset if storage == "ram" else dataset.subset([0, 1])

        with pytest.raises(ValueError, match="give cache a file, or False"):
            pipeline().select(whole, config=config(storage))

    def test_without_file(self, dataset, storage, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        before = sorted(tmp_path.iterdir())

        run(dataset, pipeline(), storage, cache=False)

        assert sorted(tmp_path.iterdir()) == before


class TestSelections:
    def test_all_selections_in_one_file(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        made = run(dataset, pipeline(), storage)
        made.save(file)

        content = json.loads(file.read_text())
        assert content["num_structures"] == N
        assert sorted(content["selections"]) == ["even", "low", "six"]

        loaded = Selections.load(file, N)
        for name in made.names():
            assert torch.equal(loaded[name], made[name])
            assert loaded.selections[name].steps == made.selections[name].steps

    def test_merge_replaces_the_same_names(self):
        a = Selections(
            4, {"x": Selection(torch.tensor([0])), "y": Selection(torch.tensor([1]))}
        )
        b = Selections(4, {"y": Selection(torch.tensor([2, 3]))})

        assert (a | b)["y"].tolist() == [2, 3] and (a | b)["x"].tolist() == [0]
        assert (b | a)["y"].tolist() == [1]

        with pytest.raises(ValueError, match="4 and 5 structures"):
            a | Selections(5, {})  # noqa: B018

    def test_a_file_of_another_dataset(self, tmp_path):
        file = tmp_path / "selections.json"
        Selections(N + 1, {}).save(file)

        with pytest.raises(ValueError, match=f"{N + 1} structures, not {N}"):
            Selections.load(file, N)

    @pytest.mark.parametrize(
        "indices, message",
        [
            ([0, N], "between 0 and"),
            ([-1, 2], "between 0 and"),
            ([3, 1], "ascending"),
            ([1, 1], "duplicates"),
            ([[0, 1]], "a list"),
        ],
    )
    def test_indices_of_a_file(self, tmp_path, indices, message):
        file = tmp_path / "selections.json"
        Selections(N, {"a": Selection(torch.tensor([0]))}).save(file)
        content = json.loads(file.read_text())
        content["selections"]["a"]["indices"] = indices
        file.write_text(json.dumps(content))

        with pytest.raises(ValueError, match=f'selection "a": .*{message}'):
            Selections.load(file, N)

    def test_not_a_file_of_selections(self, tmp_path):
        file = tmp_path / "other.json"
        file.write_text("{}")

        with pytest.raises(ValueError, match="not a file of selections"):
            Selections.load(file)
