"""Pipelines of selections: composition of indices, batches, names and the cache.

The nodes of these tests are toys, defined here: they test the pipeline, not
filters or splits of structures.
"""

import dataclasses
import hashlib
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
import yaml

from torchms.config import InvalidConfig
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
    ByProperty,
    Case,
    CoreMofVariant,
    Keep,
    Node,
    Output,
    Selection,
    Selections,
    Split,
    StandardSplit,
    Unique,
)

N = 30


def numbers(structures: Structures) -> torch.Tensor:
    return structures.properties["number"].long()


@dataclass(frozen=True)
class Multiple:
    """The structures whose number is a multiple of k: a condition of Keep."""

    k: int

    def __call__(self, structures: Structures) -> torch.Tensor:
        return numbers(structures) % self.k == 0


@dataclass(frozen=True)
class Several(Node):
    """A node of the tests with several children, given first."""

    nodes: tuple[Node, ...] = field(repr=False)

    @property
    def children(self) -> tuple[Node, ...]:
        return self.nodes


@dataclass(frozen=True)
class Below(Several):
    """Numbers below a limit, then the others: two children."""

    limit: int

    def assign(self, structures):
        below = numbers(structures) < self.limit
        return torch.stack([below, ~below])


@dataclass(frozen=True)
class Parity(Several):
    """Even and odd numbers, then every structure: reads the structures."""

    def assign(self, structures):
        even = numbers(structures) % 2 == 0
        return torch.stack([even, ~even, torch.ones_like(even)])


@dataclass(frozen=True)
class AtLeast:
    """The numbers at least a minimum: a condition with a setting of type float."""

    minimum: float

    def __call__(self, structures: Structures) -> torch.Tensor:
        return numbers(structures) >= self.minimum


def keep(condition: type, settings: dict) -> dict:
    """A Keep of a condition and its settings, as YAML reads it, with one output."""
    path = f"{condition.__module__}.{condition.__qualname__}"

    return {Keep.import_path(): {"condition": {path: settings}, "child": "a"}}


@dataclass(frozen=True)
class Wrong(Several):
    """A mask of the wrong shape."""

    def assign(self, structures):
        n_struct = len(structures.num_atoms)
        return torch.ones(len(self.children) + 1, n_struct, dtype=torch.bool)


def config(storage: str, loader_batch_size: int = 7) -> LoaderConfig:
    """Batches of 7 structures: several batches per node."""
    return LoaderConfig(storage, loader_batch_size, 0, "device")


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
    return pipeline.selections(dataset, cache, config=config(storage))


def pipeline():
    """Multiples of 2 named, then cut at 15, multiples of 3 of the ones above."""
    return Keep(
        Branch(
            Output("even"), Below((Output("low"), Keep(Output("six"), Multiple(3))), 15)
        ),
        Multiple(2),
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
        root = Parity((Output("even"), Output("odd"), Output("all")))
        selections = run(dataset, root, storage)

        assert selections["even"].tolist() == list(range(0, N, 2))
        assert selections["odd"].tolist() == list(range(1, N, 2))
        assert selections["all"].tolist() == list(range(N))

    def test_assign_is_given_batches_of_the_selection(self, dataset, storage):
        calls = []

        @dataclass(frozen=True)
        class Recorded(Multiple):
            def __call__(self, structures):
                calls.append(numbers(structures).tolist())
                return super().__call__(structures)

        root = Keep(Keep(Output("a"), Recorded(1)), Multiple(3))
        run(dataset, root, storage)

        # the 10 multiples of 3, in their order, by batches of 7
        assert calls == [[0, 3, 6, 9, 12, 15, 18], [21, 24, 27]]

    def test_the_transform_is_not_applied_to_the_nodes(self, dataset, storage):
        def drop_properties(structures):
            return dataclasses.replace(structures, properties={})

        transformed = dataset.with_transform(drop_properties)

        assert len(run(transformed, pipeline(), storage)["six"]) == 2

    def test_a_leaf_at_the_root_is_the_whole_dataset(self, dataset, storage):
        assert run(dataset, Output("all"), storage)["all"].tolist() == list(range(N))

    def test_an_empty_selection_goes_down_the_pipeline(self, dataset, storage):
        root = Keep(Keep(Output("zero"), Multiple(2)), Multiple(1000))
        assert run(dataset, root, storage)["zero"].tolist() == [0]

        root = Keep(Below((Output("a"), Output("b")), 15), Multiple(N + 1))
        selections = run(dataset, root, storage)
        assert selections["a"].tolist() == [0] and selections["b"].tolist() == []

        # an empty selection given to a node which reads the structures
        below = Below((Output("a"), Keep(Output("none"), Multiple(2))), 15)
        root = Keep(below, Multiple(N + 1))
        assert run(dataset, root, storage)["none"].tolist() == []

    def test_steps_of_a_selection(self, dataset, storage):
        steps = run(dataset, pipeline(), storage).selections["six"].steps

        assert steps == (
            "Keep(Multiple(k=2))[0]",
            "Below(limit=15)[1]",
            "Keep(Multiple(k=3))[0]",
        )

    def test_routes_are_the_steps_of_the_selections(self, dataset, storage):
        root = pipeline()
        selections = run(dataset, root, storage)

        assert root.routes() == {
            name: selection.routes for name, selection in selections.selections.items()
        }

    def test_the_configuration_is_detected(self, dataset):
        selections = pipeline().selections(dataset, cache=False)

        assert selections["six"].tolist() == [18, 24]


class TestJoined:
    """Outputs of the same name are one selection, the structures of all of them."""

    def test_the_union_of_the_outputs(self, dataset, storage):
        # below 15 and multiples of 3 above it: one selection "kept"
        root = Below((Output("kept"), Keep(Output("kept"), Multiple(3))), 15)
        selections = run(dataset, root, storage)

        expected = [n for n in range(N) if n < 15 or n % 3 == 0]
        assert selections["kept"].tolist() == expected
        assert len(selections.selections["kept"].routes) == 2

    def test_a_structure_reaching_both_is_there_once(self, dataset, storage):
        root = Branch(Output("a"), Keep(Output("a"), Multiple(2)))
        selections = run(dataset, root, storage)

        assert selections["a"].tolist() == list(range(N))

    def test_the_other_names_are_not_joined(self, dataset, storage):
        root = Below((Output("a"), Output("b")), 15)
        selections = run(dataset, root, storage)

        assert selections["a"].tolist() == list(range(15))
        assert selections["b"].tolist() == list(range(15, N))

    def test_kept_in_the_file(self, dataset, storage, tmp_path):
        root = Below((Output("kept"), Keep(Output("kept"), Multiple(3))), 15)
        file = tmp_path / "selections.json"
        made = run(dataset, root, storage, cache=file)

        again = run(dataset, root, storage, cache=file)
        assert torch.equal(again["kept"], made["kept"])
        assert again.routes() == root.routes()

    def test_the_digest_of_a_pipeline_without_joined_names_stays(self):
        """The files of selections made before the outputs were joined stay valid."""
        split = Split(
            Output("train"), Output("val"), Output("test"), ratios=(0.8, 0.1, 0.1)
        )
        pipeline_of_the_guide = Keep(
            Unique(split), Filter(maximum={"total_energy": 0.0})
        )

        assert pipeline_of_the_guide.digest() == "b86684a4d2fc"

    def test_a_file_of_version_2_is_read(self, tmp_path):
        file = tmp_path / "selections.json"
        file.write_text(
            json.dumps(
                {
                    "format": "torchms-selections",
                    "version": 2,
                    "num_structures": N,
                    "pipeline": None,
                    "code": {},
                    "selections": {"a": {"steps": ["x[0]"], "indices": [1, 4]}},
                }
            )
        )

        loaded = Selections.load(file, N)
        assert loaded["a"].tolist() == [1, 4]
        assert loaded.selections["a"].routes == (("x[0]",),)


class TestErrors:
    def test_a_joined_selection_has_no_steps(self):
        joined = Selection(torch.tensor([0]), (("x",), ("y",)))

        with pytest.raises(ValueError, match="2 routes"):
            joined.steps  # pylint: disable=pointless-statement

    def test_one_row_per_child(self, dataset, storage):
        with pytest.raises(ValueError, match=r"shape \(1, 7\)"):
            run(dataset, Wrong((Output("a"),)), storage)

    def test_a_node_without_assign(self, dataset, storage):
        @dataclass(frozen=True)
        class Nothing(Several):
            pass

        with pytest.raises(NotImplementedError, match="Nothing must define assign"):
            run(dataset, Nothing((Output("a"),)), storage)

    def test_a_leaf_has_a_name(self):
        with pytest.raises(ValueError, match="name"):
            Output("")


def computed_again(*args):
    raise AssertionError("computed again")


def five():
    """Another pipeline, which names the same selection as pipeline()."""
    return Keep(Output("six"), Multiple(5))


@pytest.fixture
def mp20(tmp_path, structures) -> HDF5Dataset:
    """A dataset with a file of its own, where the selections go by default."""
    HDF5Dataset.from_structures(tmp_path / "mp-20.hdf5", structures)

    return HDF5Dataset(tmp_path / "mp-20.hdf5")


def files(directory) -> list[str]:
    return sorted(path.name for path in directory.glob("*.selections.*.json"))


class TestCache:
    def test_selections_are_taken_from_the_file(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        monkeypatch.setattr(Keep, "assign", computed_again)
        monkeypatch.setattr(Below, "assign", computed_again)
        # the dataset is not even loaded
        monkeypatch.setattr("torchms.data.loader.node.place", computed_again)

        again = run(dataset, pipeline(), storage, file)
        assert again["six"].tolist() == [18, 24]

    def test_the_file_is_next_to_the_dataset_by_default(self, tmp_path, mp20):
        made = pipeline().selections(mp20, config=config("file"))

        file = Selections.default_file(mp20, pipeline().digest())
        assert file == str(tmp_path / f"mp-20.selections.{pipeline().digest()}.json")
        assert Selections.load(file).names() == ["even", "low", "six"]
        assert made["six"].tolist() == [18, 24]

    def test_one_file_per_pipeline(self, tmp_path, mp20, monkeypatch):
        pipeline().selections(mp20, config=config("file"))
        five().selections(mp20, config=config("file"))

        assert len(files(tmp_path)) == 2

        # switching back: each pipeline reads its own file
        monkeypatch.setattr(Keep, "assign", computed_again)
        monkeypatch.setattr("torchms.data.loader.node.place", computed_again)

        assert pipeline().selections(mp20, config=config("file"))["six"].tolist() == [
            18,
            24,
        ]
        assert five().selections(mp20, config=config("file"))["six"].tolist() == [
            0,
            5,
            10,
            15,
            20,
            25,
        ]

    def test_an_edited_pipeline_gets_a_new_file(self, tmp_path, mp20):
        pipeline().selections(mp20, config=config("file"))
        before = {name: (tmp_path / name).read_text() for name in files(tmp_path)}

        edited = dataclasses.replace(pipeline(), condition=Multiple(4))
        assert edited.selections(mp20, config=config("file"))["even"].tolist() == list(
            range(0, N, 4)
        )

        # the file of the first pipeline is untouched
        assert len(files(tmp_path)) == 2
        for name, content in before.items():
            assert (tmp_path / name).read_text() == content

    def test_the_digest_is_the_identity_of_the_pipeline(self):
        digest = pipeline().digest()

        assert len(digest) == 12 and int(digest, 16) >= 0
        assert pipeline().digest() == digest
        assert dataclasses.replace(pipeline(), condition=Multiple(3)).digest() != digest
        assert Keep(Output("x"), Multiple(2)).digest() != (
            Keep(Output("y"), Multiple(2)).digest()
        )
        assert Keep(Output("x"), Multiple(2)).digest() != (
            Keep(Output("x"), AtLeast(2.0)).digest()
        )

    def test_the_file_of_another_pipeline(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        with pytest.raises(ValueError, match="selections of another pipeline"):
            run(dataset, five(), storage, file)

        # the file is not changed: its own pipeline reads it
        assert Selections.load(file).routes() == pipeline().routes()

    def test_the_file_records_its_pipeline_and_its_code(
        self, dataset, storage, tmp_path
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        saved = Selections.load(file)
        assert saved.pipeline == pipeline().to_mapping()
        assert saved.code == pipeline().code()
        assert sorted(saved.code) == sorted({__name__, "torchms.data.loader.node"})

    def test_a_class_defined_in_a_function_is_cached(self, dataset, storage, tmp_path):
        @dataclass(frozen=True)
        class Local(Multiple):
            pass

        file = tmp_path / "selections.json"
        made = run(dataset, Keep(Output("a"), Local(3)), storage, file)

        assert Selections.load(file).pipeline is None
        assert Selections.load(file)["a"].tolist() == made["a"].tolist()

    def test_a_change_of_the_code_computes_again(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        # a commit, or a change not committed, of the module of Multiple
        version = Node.version
        monkeypatch.setattr(
            Node,
            "version",
            staticmethod(
                lambda module: "changed" if module == __name__ else version(module)
            ),
        )
        monkeypatch.setattr(
            Multiple, "__call__", lambda self, structures: numbers(structures) % 4 == 0
        )

        # same routes, other code: computed again and written over
        assert run(dataset, pipeline(), storage, file)["even"].tolist() == list(
            range(0, N, 4)
        )
        assert Selections.load(file).code[__name__] == "changed"
        assert Selections.load(file)["even"].tolist() == list(range(0, N, 4))

    def test_a_module_without_file_computes_again(
        self, dataset, storage, tmp_path, monkeypatch
    ):
        # a notebook, or code run from stdin
        module = types.ModuleType("typed_in")
        module.__file__ = "<stdin>"
        monkeypatch.setitem(sys.modules, "typed_in", module)
        assert Node.version("typed_in") == "unknown"

        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)

        version = Node.version
        monkeypatch.setattr(
            Node,
            "version",
            staticmethod(lambda name: "unknown" if name == __name__ else version(name)),
        )
        calls = []
        assign = Below.assign
        monkeypatch.setattr(
            Below, "assign", lambda self, s: calls.append(1) or assign(self, s)
        )

        run(dataset, pipeline(), storage, file)
        run(dataset, pipeline(), storage, file)
        assert len(calls) > 0 and len(calls) % 2 == 0  # computed at both calls

    def test_the_version_of_a_module_in_git_is_its_file(self):
        """A commit, or a change of another file, keeps the selections."""
        file = Path(sys.modules["torchms.data.loader.node"].__file__)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()[:12]

        assert Node.version("torchms.data.loader.node") == f"file {digest}"

    def test_the_version_of_a_module_out_of_git(self, tmp_path, monkeypatch):
        source = tmp_path / "my_nodes.py"
        source.write_text("VALUE = 1\n")
        spec = importlib.util.spec_from_file_location("my_nodes", source)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "my_nodes", module)

        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        assert Node.version("my_nodes") == f"file {digest}"

        source.write_text("VALUE = 2\n")
        assert Node.version("my_nodes") != f"file {digest}"

    def test_a_file_of_another_dataset(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        Selections(N + 1, {}).save(file)

        with pytest.raises(ValueError, match=f"{N + 1} structures, not {N}"):
            run(dataset, pipeline(), storage, file)

    def test_a_file_of_the_first_version_is_refused(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)
        content = json.loads(file.read_text())
        content["version"] = 1
        file.write_text(json.dumps(content))

        with pytest.raises(ValueError, match="version"):
            run(dataset, pipeline(), storage, file)

    def test_without_file(self, dataset, storage, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        before = sorted(tmp_path.iterdir())

        run(dataset, pipeline(), storage, cache=False)

        assert sorted(tmp_path.iterdir()) == before


class TestDefaultFile:
    """Where Node.selections keeps the selections when it is given no file."""

    @pytest.fixture(autouse=True)
    def cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TORCHMS_CACHE", str(tmp_path / "cache"))
        return tmp_path / "cache"

    def test_a_subset_has_a_file_of_its_rows(self, tmp_path, mp20, monkeypatch):
        part = mp20.subset([1, 4, 7, 10, 13, 16, 19, 22, 25])
        made = pipeline().selections(part, config=config("file"))

        (name,) = files(tmp_path)
        assert name.startswith("mp-20.rows-") and pipeline().digest() in name

        # the same rows: taken from the file
        monkeypatch.setattr(Keep, "assign", computed_again)
        monkeypatch.setattr(Below, "assign", computed_again)
        again = pipeline().selections(
            mp20.subset([1, 4, 7, 10, 13, 16, 19, 22, 25]), config=config("file")
        )
        assert again.routes() == made.routes()
        for selection in made.names():
            assert again[selection].tolist() == made[selection].tolist()

    def test_a_part_has_a_file_of_its_rows(self, tmp_path, mp20):
        small = Keep(Output("small"), Filter(maximum={"number": 14.0}))
        part = mp20.subset(small.selections(mp20, cache=False)["small"])
        pipeline().selections(part, config=config("file"))
        pipeline().selections(part, config=config("file"))

        assert len(files(tmp_path)) == 1

    def test_other_rows_have_another_file(self, tmp_path, mp20):
        for rows in ([0, 1, 2, 3], [0, 1, 2, 4], [3, 2, 1, 0]):
            pipeline().selections(mp20.subset(rows), config=config("file"))

        assert len(files(tmp_path)) == 3

    def test_in_memory_nothing_is_kept(self, structures, tmp_path, cache, monkeypatch):
        monkeypatch.chdir(tmp_path)
        before = sorted(tmp_path.iterdir())

        made = pipeline().selections(InMemoryDataset(structures), config=config("ram"))

        assert made["six"].tolist() == [18, 24]
        assert Selections.default_file(InMemoryDataset(structures), "digest") is None
        assert sorted(tmp_path.iterdir()) == before

    def test_a_file_of_hugging_face_goes_to_the_cache(
        self, tmp_path, cache, structures
    ):
        snapshot = tmp_path / "hub" / "datasets--org--name" / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        HDF5Dataset.from_structures(snapshot / "all.hdf5", structures)

        pipeline().selections(HDF5Dataset(snapshot / "all.hdf5"), config=config("file"))

        assert files(snapshot) == []
        assert files(cache / "selections" / "org--name" / "abc123") == [
            f"all.selections.{pipeline().digest()}.json"
        ]

    def test_a_file_of_a_subdirectory_of_a_repository(self, tmp_path, cache):
        file = (
            tmp_path / "datasets--org--name" / "snapshots" / "abc123" / "qm9" / "x.hdf5"
        )

        assert Selections.hub_directory(file) == str(
            cache / "selections" / "org--name" / "abc123" / "qm9"
        )

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere"
    )
    def test_a_directory_which_cannot_be_written(self, tmp_path, cache, structures):
        directory = tmp_path / "shared"
        directory.mkdir()
        HDF5Dataset.from_structures(directory / "mp-20.hdf5", structures)
        directory.chmod(0o555)
        try:
            pipeline().selections(
                HDF5Dataset(directory / "mp-20.hdf5"), config=config("file")
            )
        finally:
            directory.chmod(0o755)

        assert files(directory) == []
        (local,) = (cache / "selections" / "local").iterdir()
        assert files(local) == [f"mp-20.selections.{pipeline().digest()}.json"]

    def test_a_path_goes_next_to_its_file(self, tmp_path, mp20):
        made = pipeline().selections(
            load_dataset(tmp_path / "mp-20.hdf5"), config=config("file")
        )

        assert files(tmp_path) == [f"mp-20.selections.{pipeline().digest()}.json"]
        assert made["six"].tolist() == [18, 24]

        # a string too
        again = pipeline().selections(
            load_dataset(str(tmp_path / "mp-20.hdf5")), config=config("file")
        )
        assert again["six"].tolist() == [18, 24]

    def test_a_name_is_downloaded_then_kept_in_the_cache(
        self, tmp_path, cache, structures, monkeypatch
    ):
        snapshot = tmp_path / "hub" / "datasets--org--mp-20" / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        HDF5Dataset.from_structures(snapshot / "all.hdf5", structures)
        calls = []

        def hf_hub_download(repo_id, filename, repo_type=None, **kwargs):
            calls.append((repo_id, filename, repo_type, kwargs))
            return str(snapshot / "all.hdf5")

        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.hf_hub_download = hf_hub_download
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        made = pipeline().selections(load_dataset("mp-20"), config=config("file"))

        assert calls == [("materials-toolkits/mp-20", "all.hdf5", "dataset", {})]
        assert made["six"].tolist() == [18, 24]
        assert files(cache / "selections" / "org--mp-20" / "abc123") == [
            f"all.selections.{pipeline().digest()}.json"
        ]
        assert numbers(HDF5Dataset(snapshot / "all.hdf5")[made["six"]]).tolist() == [
            18,
            24,
        ]

    def test_an_unknown_name(self):
        with pytest.raises(KeyError, match="unknown dataset"):
            load_dataset("nothing")


class TestKeep:
    """Keep and its conditions: the one node which drops structures."""

    def test_the_repr_has_the_settings_which_changed(self):
        node = Keep(Output("a"), Filter(max_atoms=64, maximum={"total_energy": 0.0}))

        assert repr(node) == "Keep(Filter(max_atoms=64, maximum={'total_energy': 0.0}))"
        assert repr(Keep(Output("a"), Filter())) == "Keep(Filter())"

    def test_the_structures_which_pass_the_condition(self, dataset, storage):
        condition = Filter(maximum={"number": 20}, periodic=True)
        selections = run(dataset, Keep(Output("a"), condition), storage)

        every = dataset[torch.arange(len(dataset))]
        kept = condition(every).nonzero().squeeze(1)
        assert selections["a"].tolist() == kept.tolist() == list(range(0, 21, 2))

    def test_equal_conditions_have_one_digest(self):
        def node(condition):
            return Keep(Output("a"), condition)

        assert (
            node(Filter(max_atoms=64)).digest() == node(Filter(max_atoms=64)).digest()
        )
        assert (
            node(Filter(max_atoms=64)).digest() != node(Filter(max_atoms=65)).digest()
        )
        assert node(Multiple(2)).digest() != node(Multiple(3)).digest()

    @pytest.mark.parametrize(
        "condition",
        [
            lambda structures: numbers(structures) > 3,
            len,
            Filter,
            Selections(N, {}),
        ],
    )
    def test_what_is_not_a_condition(self, condition):
        with pytest.raises(TypeError, match="frozen dataclass"):
            Keep(Output("a"), condition)

    def test_a_dataclass_which_is_not_frozen(self):
        @dataclass
        class Mutable:
            def __call__(self, structures):
                return numbers(structures) > 3

        with pytest.raises(TypeError, match="frozen dataclass"):
            Keep(Output("a"), Mutable())

    def test_the_child_comes_first(self):
        with pytest.raises(TypeError, match=r"Keep\(child, condition\)"):
            Keep(Filter(), Output("a"))

    def test_the_code_of_the_condition_is_tracked(self):
        assert Keep(Output("a"), Multiple(2)).modules() == {
            "torchms.data.loader.node",
            __name__,
        }
        assert "torchms.data.filters" in Keep(Output("a"), Filter()).code()

    def test_yaml_with_tuples_and_dictionaries(self, tmp_path):
        root = Keep(
            CoreMofVariant(Output("a"), "ncr"),
            Filter(
                elements=(1, 6, 8),
                exclude_elements=(16,),
                maximum={"total_energy": 0.0},
                known=("band_gap",),
            ),
        )
        root.save(tmp_path / "pipeline.yaml")

        written = yaml.safe_load((tmp_path / "pipeline.yaml").read_text())
        condition = written["torchms.data.loader.node.Keep"]["condition"]
        assert condition == {
            "torchms.data.filters.Filter": {
                "exclude_elements": [16],
                "elements": [1, 6, 8],
                "maximum": {"total_energy": 0.0},
                "known": ["band_gap"],
            }
        }

        loaded = Node.load(tmp_path / "pipeline.yaml")
        assert loaded == root
        assert loaded.digest() == root.digest()

    def test_a_condition_with_an_unknown_setting(self):
        with pytest.raises(InvalidConfig, match=r"unknown fields \['max'\]"):
            Node.from_mapping(keep(Filter, {"max": 3}))


class TestSelections:
    def test_all_selections_in_one_file(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        made = run(dataset, pipeline(), storage)
        made.save(file)

        content = json.loads(file.read_text())
        assert content["num_structures"] == N
        assert sorted(content["selections"]) == ["even", "low", "six"]
        assert content["version"] == 3

        loaded = Selections.load(file, N)
        for name in made.names():
            assert torch.equal(loaded[name], made[name])
            assert loaded.selections[name].routes == made.selections[name].routes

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


class TestYaml:
    def test_a_pipeline_is_saved_and_loaded(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        pipeline().save(file)

        loaded = Node.load(file)
        assert loaded == pipeline()
        assert loaded.routes() == pipeline().routes()

    def test_the_layout_of_the_file(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        pipeline().save(file)

        keep, below = Keep.import_path(), Below.import_path()
        multiple = f"{__name__}.Multiple"
        # the settings of a node, then its children
        assert yaml.safe_load(file.read_text()) == {
            keep: {
                "condition": {multiple: {"k": 2}},
                "child": {
                    "torchms.data.loader.node.Branch": {
                        "nodes": [
                            "even",
                            {
                                below: {
                                    "limit": 15,
                                    "nodes": [
                                        "low",
                                        {
                                            keep: {
                                                "condition": {multiple: {"k": 3}},
                                                "child": "six",
                                            }
                                        },
                                    ],
                                }
                            },
                        ]
                    }
                },
            }
        }

    def test_a_loaded_pipeline_runs(self, dataset, storage, tmp_path):
        file = tmp_path / "pipeline.yaml"
        pipeline().save(file)

        loaded = run(dataset, Node.load(file), storage)
        built = run(dataset, pipeline(), storage)
        for name in built.names():
            assert torch.equal(loaded[name], built[name])

    def test_the_settings_are_typed(self):
        node = Node.from_mapping(keep(AtLeast, {"minimum": 3}))
        # an integer for a float is a float: the steps are the same
        assert node == Keep(Output("a"), AtLeast(3.0))
        assert isinstance(node.condition.minimum, float)

        with pytest.raises(InvalidConfig, match="must be int, found float"):
            Node.from_mapping(keep(Multiple, {"k": 2.5}))
        with pytest.raises(InvalidConfig, match=r"unknown fields \['j'\]"):
            Node.from_mapping(keep(Multiple, {"k": 2, "j": 1}))
        with pytest.raises(InvalidConfig, match=r"missing fields \['k'\]"):
            Node.from_mapping(keep(Multiple, {}))

    def test_the_place_of_an_error_is_named(self):
        branch = {"torchms.data.loader.Branch": {"nodes": ["a", {"x": 1}]}}

        with pytest.raises(InvalidConfig, match=r"pipeline.nodes\[1\]"):
            Node.from_mapping(branch)

    @pytest.mark.parametrize(
        "value, message",
        [
            ({"a": 1, "b": 2}, "one class of node"),
            (3, "one class of node"),
            ({"torchms.data.nothing.Node": {}}, "is not a class"),
            ({"torchms.data.loader.Nothing": {}}, "is not a class"),
            ({"torchms.data.loader.Selections": {}}, "is not a Node"),
            ({"torchms.data.loader.Branch": {"nodes": "a"}}, "must be a list"),
            ({"torchms.data.loader.Branch": {"children": ["a"]}}, "unknown fields"),
            ({"torchms.data.loader.Keep": {"child": "a"}}, "one class of"),
            ({"torchms.data.loader.Keep": {"condition": 3}}, "one class of"),
            (
                {"torchms.data.loader.Keep": {"condition": {"math.pi": {}}}},
                "is not a class",
            ),
            (
                {"torchms.data.loader.Keep": {"condition": {"pathlib.Path": {}}}},
                "is not a dataclass",
            ),
            (
                {"torchms.data.loader.Output": {"name": "a", "child": "b"}},
                r"unknown fields \['child'\]",
            ),
        ],
    )
    def test_what_is_not_a_pipeline(self, value, message):
        with pytest.raises(InvalidConfig, match=message):
            Node.from_mapping(value)

    def test_the_long_form_of_a_leaf(self):
        output = {"torchms.data.loader.Output": {"name": "a"}}

        assert Node.from_mapping(output) == Output("a")

    def test_a_class_defined_in_a_function_is_not_saved(self, tmp_path):
        @dataclass(frozen=True)
        class Local:
            def __call__(self, structures):
                return numbers(structures) > 0

        with pytest.raises(ValueError, match="defined in a function"):
            Keep(Output("a"), Local()).save(tmp_path / "pipeline.yaml")


def split_of(ratios, seed=0, names=None):
    """A Split of ratios, its outputs named by their positions by default."""
    names = names or [str(index) for index in range(len(ratios))]

    return Split(*(Output(name) for name in names), ratios=ratios, seed=seed)


def train_val_test(ratios=(0.8, 0.1, 0.1), seed=0):
    return split_of(ratios, seed, ["train", "val", "test"])


class TestSplit:
    def test_every_structure_in_one_part(self, dataset, storage):
        selections = run(dataset, train_val_test(), storage)

        sizes = [len(selections[name]) for name in ("train", "val", "test")]
        assert sizes == [24, 3, 3]

        together = torch.cat([selections[name] for name in selections.names()])
        assert sorted(together.tolist()) == list(range(N))

    @pytest.mark.parametrize(
        "ratios", [(0.8, 0.1, 0.1), (0.5, 0.5), (1.0,), (0.3, 0.3, 0.3, 0.1)]
    )
    @pytest.mark.parametrize("n", [0, 1, 10, 37, 1000])
    def test_the_parts(self, n, ratios):
        parts = split_of(ratios, seed=3).positions(n)

        assert len(parts) == len(ratios)
        assert torch.cat(parts).sort().values.tolist() == list(range(n))
        for part, ratio in zip(parts, ratios):
            assert abs(len(part) - ratio * n) <= 1
            assert (part[1:] > part[:-1]).all() and part.dtype == torch.int64

    def test_the_parts_of_the_selection(self, dataset, storage):
        selections = run(dataset, train_val_test(), storage)

        for name, part in zip(("train", "val", "test"), train_val_test().positions(N)):
            assert torch.equal(selections[name], part)

    def test_the_structures_are_not_read(self, dataset, storage, monkeypatch):
        monkeypatch.setattr(Node, "dispatch", computed_again)

        assert len(run(dataset, train_val_test(), storage)["train"]) == 24

    def test_a_split_of_a_selection(self, dataset, storage):
        root = Keep(train_val_test((0.5, 0.3, 0.2)), Multiple(3))
        selections = run(dataset, root, storage)

        # the 10 multiples of 3 are split, as 10 positions are
        multiples = torch.arange(0, N, 3)
        parts = split_of((0.5, 0.3, 0.2)).positions(10)
        for name, local in zip(("train", "val", "test"), parts):
            assert selections[name].tolist() == multiples[local].tolist()

    def test_the_seed(self, dataset, storage):
        first = run(dataset, train_val_test(seed=0), storage)
        second = run(dataset, train_val_test(seed=1), storage)

        assert not torch.equal(first["test"], second["test"])
        assert train_val_test(seed=0).digest() != train_val_test(seed=1).digest()

        again = run(dataset, train_val_test(seed=0), storage)
        assert torch.equal(first["test"], again["test"])

        # drawn at random, not the first half
        drawn = split_of((0.5, 0.5), seed=1).positions(100)[0]
        assert drawn.tolist() != list(range(50))

    @pytest.mark.parametrize(
        "ratios, message",
        [
            ((), "must have children"),
            ((1.5, -0.5), "positive"),
            ((1.0, 0.0), "positive"),
            ((0.5, 0.4), "sum to 1"),
            ((0.7, 0.7), "sum to 1"),
        ],
    )
    def test_wrong_ratios(self, ratios, message):
        with pytest.raises(ValueError, match=message):
            split_of(ratios)

    def test_one_ratio_per_child(self):
        with pytest.raises(ValueError, match="2 children, 3 ratios"):
            Split(Output("train"), Output("test"), ratios=(0.5, 0.25, 0.25))
        with pytest.raises(TypeError, match="ratios of a split are a sequence"):
            Split(Output("train"), ratios=1.0)
        with pytest.raises(TypeError, match="missing 1 required keyword"):
            Split(Output("train"), Output("test"))  # pylint: disable=missing-kwoa

    def test_the_key_of_the_parts(self):
        """The key saved with the selections: a file of selections stays valid."""
        assert train_val_test().routes()["val"] == (
            ("Split(fractions=(0.8, 0.1, 0.1), seed=0)[1]",),
        )

    def test_saved_and_loaded(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        train_val_test(seed=3).save(file)

        assert yaml.safe_load(file.read_text()) == {
            "torchms.data.loader.split.Split": {
                "ratios": [0.8, 0.1, 0.1],
                "seed": 3,
                "nodes": ["train", "val", "test"],
            }
        }
        assert Node.load(file) == train_val_test(seed=3)

    def test_a_loaded_split_is_checked(self):
        def split(**settings):
            return Node.from_mapping({"torchms.data.loader.Split": settings})

        with pytest.raises(InvalidConfig, match="sum to 1"):
            split(nodes=["a", "b"], ratios=[0.5, 0.4])
        with pytest.raises(InvalidConfig, match="2 children, 1 ratios"):
            split(nodes=["a", "b"], ratios=[1.0])
        with pytest.raises(InvalidConfig, match=r"missing fields \['ratios'\]"):
            split(nodes=["a", "b"])
        with pytest.raises(
            InvalidConfig, match=r'"pipeline.ratios\[1\]" must be float'
        ):
            split(nodes=["a", "b"], ratios=[0.5, "half"])
        with pytest.raises(InvalidConfig, match=r"unknown fields \['parts'\]"):
            split(parts=[{"node": "a", "fraction": 1.0}])


@pytest.fixture
def merged(storage, tmp_path, structures):
    """The structures with the part of a split they come from: number % 3."""
    number = structures.properties["number"]
    parted = dataclasses.replace(
        structures, properties={"number": number, "split": number % 3}
    )
    if storage == "ram":
        return InMemoryDataset(parted)

    file = tmp_path / "all.hdf5"
    HDF5Dataset.from_structures(file, parted)

    return HDF5Dataset(file)


def standard_split():
    return StandardSplit(Output("train"), Output("val"), Output("test"))


class TestByProperty:
    def test_the_published_split(self, merged, storage):
        selections = run(merged, standard_split(), storage)

        for part, name in enumerate(("train", "val", "test")):
            assert selections[name].tolist() == list(range(part, N, 3))

    def test_after_a_filter(self, merged, storage):
        selections = run(merged, Keep(standard_split(), Multiple(2)), storage)

        # the even numbers, in the part of their number
        assert selections["train"].tolist() == [0, 6, 12, 18, 24]
        assert selections["val"].tolist() == [4, 10, 16, 22, 28]
        assert selections["test"].tolist() == [2, 8, 14, 20, 26]

    def test_values_of_the_children(self, merged, storage):
        root = Keep(
            ByProperty(
                "split",
                Case(Output("train"), 2.0),
                Case(Output("val"), 0.0),
                Case(Output("test"), 1.0),
            ),
            Multiple(2),
        )
        selections = run(merged, root, storage)

        assert selections["train"].tolist() == [2, 8, 14, 20, 26]

    def test_another_property(self, dataset, storage):
        root = Below(
            (
                ByProperty(
                    "number",
                    Case(Output("zero"), 0.0),
                    Case(Output("two"), 2.0),
                    Case(Output("one"), 1.0),
                ),
                Output("rest"),
            ),
            3,
        )
        selections = run(dataset, root, storage)

        assert [selections[name].tolist() for name in ("zero", "one", "two")] == [
            [0],
            [1],
            [2],
        ]

    def test_a_value_without_a_child(self, merged, storage):
        root = StandardSplit(Output("train"), Output("val"))

        with pytest.raises(ValueError, match='of a batch have a value of "split"'):
            run(merged, root, storage)

    def test_a_structure_without_the_value(self, structures):
        # NaN: the property of a structure saved without it
        split = torch.zeros(N)
        split[3] = float("nan")
        structures.properties["split"] = split

        with pytest.raises(ValueError, match="1 of the 30 structures"):
            standard_split().assign(structures)

    def test_a_missing_property(self, dataset, storage):
        with pytest.raises(ValueError, match='no property "split"'):
            run(dataset, standard_split(), storage)

    def test_each_child_with_its_value(self):
        with pytest.raises(TypeError, match=r"Case\(node, value\)"):
            ByProperty("split", Output("train"), Output("val"))
        with pytest.raises(ValueError, match="must have cases"):
            ByProperty("split")

        value = {"torchms.data.loader.ByProperty": {"name": "split", "cases": ["a"]}}
        with pytest.raises(InvalidConfig, match=r"cases\[0\]"):
            Node.from_mapping(value)

    def test_the_keys_of_the_parts(self):
        """The keys saved with the selections: a file of selections stays valid."""
        assert standard_split().routes()["val"] == (
            ("StandardSplit(name='split', values=None)[1]",),
        )
        node = ByProperty("x", Case(Output("a"), 1), Case(Output("b"), 2))
        assert node.routes()["b"] == (("ByProperty(name='x', values=(1.0, 2.0))[1]",),)

    def test_saved_and_loaded(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        standard_split().save(file)

        assert yaml.safe_load(file.read_text()) == {
            "torchms.data.loader.property.StandardSplit": {
                "nodes": ["train", "val", "test"],
            }
        }
        assert Node.load(file) == standard_split()

        cases = [{"node": "a", "value": 1}, {"node": "b", "value": 2}]
        loaded = Node.from_mapping(
            {"torchms.data.loader.ByProperty": {"name": "x", "cases": cases}}
        )
        assert loaded == ByProperty("x", Case(Output("a"), 1.0), Case(Output("b"), 2.0))
        assert loaded.to_mapping() == {
            "torchms.data.loader.property.ByProperty": {"name": "x", "cases": cases}
        }


@pytest.fixture
def published(storage, tmp_path, structures):
    """The structures with the properties of the published files.

    unique: 1 for the even numbers; variant: number % 4, asr, fsr, ion, ncr.
    """
    number = structures.properties["number"]
    properties = {
        "number": number,
        "unique": (number % 2 == 0).float(),
        "variant": number % 4,
    }
    marked = dataclasses.replace(structures, properties=properties)
    if storage == "ram":
        return InMemoryDataset(marked)

    file = tmp_path / "all.hdf5"
    HDF5Dataset.from_structures(file, marked)

    return HDF5Dataset(file)


class TestPublished:
    def test_unique(self, published, storage):
        selections = run(published, Unique(Output("unique")), storage)

        assert selections["unique"].tolist() == list(range(0, N, 2))

    def test_a_variant(self, published, storage):
        root = CoreMofVariant(Output("fsr"), "fsr")

        assert run(published, root, storage)["fsr"].tolist() == list(range(1, N, 4))

    def test_every_variant(self, published, storage):
        root = Branch(
            *(CoreMofVariant(Output(name), name) for name in CoreMofVariant.VARIANTS)
        )
        selections = run(published, root, storage)

        for value, name in enumerate(CoreMofVariant.VARIANTS):
            assert selections[name].tolist() == list(range(value, N, 4))

    def test_an_unknown_variant(self):
        with pytest.raises(ValueError, match="unknown variant"):
            CoreMofVariant(Output("a"), "xyz")
        with pytest.raises(InvalidConfig, match="unknown variant"):
            Node.from_mapping(
                {CoreMofVariant.import_path(): {"variant": "xyz", "child": "a"}}
            )

    def test_one_child(self):
        with pytest.raises(TypeError):
            Unique(Output("a"), Output("b"))  # pylint: disable=too-many-function-args
        with pytest.raises(TypeError, match=r"CoreMofVariant\(child, variant\)"):
            CoreMofVariant("asr", Output("a"))

    def test_without_the_property(self, dataset, storage):
        with pytest.raises(ValueError, match='no property "unique"'):
            run(dataset, Unique(Output("unique")), storage)
        with pytest.raises(ValueError, match='no property "variant"'):
            run(dataset, CoreMofVariant(Output("asr"), "asr"), storage)

    def test_yaml(self, tmp_path):
        root = Branch(Unique(Output("unique")), CoreMofVariant(Output("ncr"), "ncr"))
        root.save(tmp_path / "pipeline.yaml")
        text = (tmp_path / "pipeline.yaml").read_text()

        assert "torchms.data.loader.property.CoreMofVariant" in text
        assert "variant: ncr" in text
        assert Node.load(tmp_path / "pipeline.yaml") == root


class TestParts:
    """The indices of a selection give the part of its dataset."""

    def test_the_part_of_a_selection(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"

        for _ in range(2):  # computed, then read from the file
            selections = run(dataset, pipeline(), storage, file)
            six = dataset.subset(selections["six"])

            assert type(six) is type(dataset)
            assert numbers(six[:]).tolist() == selections["six"].tolist() == [18, 24]

    def test_a_dataset_of_several_sources_keeps_them(self, structures):
        half = len(structures.num_atoms) // 2
        together = InMemoryDataset.concat(
            [
                InMemoryDataset(structures.select(torch.arange(half)), sources=["a"]),
                InMemoryDataset(
                    structures.select(torch.arange(half, N)), sources=["b"]
                ),
            ]
        )
        selections = pipeline().selections(together, cache=False)

        assert together.subset(selections["six"]).sources == ("a", "b")

    def test_read_from_a_file_alone(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)
        loaded = Selections.load(file)

        assert numbers(dataset.subset(loaded["six"])[:]).tolist() == [18, 24]

    def test_an_unknown_selection(self, dataset, storage):
        with pytest.raises(KeyError):
            _ = run(dataset, pipeline(), storage)["seven"]

    def test_only_indices_are_kept(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        selections = run(dataset, pipeline(), storage, file)

        assert "dataset" not in json.loads(file.read_text())
        loaded = Selections.load(file)
        assert loaded.routes() == selections.routes()
        assert loaded["six"].tolist() == selections["six"].tolist()

    def test_the_parts_given_to_the_loader(self, dataset, storage):
        selections = run(
            dataset, Parity((Output("even"), Output("odd"), Output("all"))), storage
        )

        loader = auto_loader(
            dataset.subset(selections["even"]),
            dataset.subset(selections["odd"]),
            batch_size=4,
            device="cpu",
        )
        assert len(loader.dataset.sources) == 2
        assert len(loader.dataset) == len(dataset)

    def test_the_parts_of_a_source_mixed(self, dataset, storage):
        pipeline = Parity((Output("even"), Output("odd"), Output("all")))
        outputs = dataset.select(pipeline, cache=False)
        loader = auto_loader(
            outputs["even"],
            outputs["odd"],
            batch_size=4,
            shares=(1, 3),
            config=LoaderConfig("ram", 4, 0, "device"),
            device="cpu",
        )

        assert len(loader.dataset.sources) == 2
        for batch in loader:
            assert batch.source.tolist() == [0, 1, 1, 1]
            assert (numbers(batch) % 2 == batch.source).all()
