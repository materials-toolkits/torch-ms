"""Pipelines of selections: composition of indices, batches, names and the cache.

The nodes of these tests are toys, defined here: they test the pipeline, not
filters or splits of structures.
"""

import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from dataclasses import dataclass

import pytest
import torch
import yaml

from torchms.config import InvalidConfig
from torchms.data import (
    Filter,
    HDF5Dataset,
    InMemoryDataset,
    LoaderConfig,
    LoaderSet,
    Source,
    Structures,
    auto_loader,
)
from torchms.data.selection import (
    Branch,
    ByProperty,
    CoreMofVariant,
    Keep,
    Leaf,
    Node,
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
class AtLeast:
    """The numbers at least a minimum: a condition with a setting of type float."""

    minimum: float

    def __call__(self, structures: Structures) -> torch.Tensor:
        return numbers(structures) >= self.minimum


def keep(condition: type, settings: dict) -> dict:
    """A Keep of a condition and its settings, as YAML reads it, with one leaf."""
    path = f"{condition.__module__}.{condition.__qualname__}"

    return {Keep.import_path(): {"condition": {path: settings}, "children": ["a"]}}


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
    return Keep(
        Multiple(2),
        children=(
            Branch(
                children=(
                    Leaf("even"),
                    Below(
                        15,
                        children=(
                            Leaf("low"),
                            Keep(Multiple(3), children=(Leaf("six"),)),
                        ),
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
            def __call__(self, structures):
                calls.append(numbers(structures).tolist())
                return super().__call__(structures)

        root = Keep(Multiple(3), children=(Keep(Recorded(1), children=(Leaf("a"),)),))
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
        root = Keep(
            Multiple(1000), children=(Keep(Multiple(2), children=(Leaf("zero"),)),)
        )
        assert run(dataset, root, storage)["zero"].tolist() == [0]

        root = Keep(
            Multiple(N + 1), children=(Below(15, children=(Leaf("a"), Leaf("b"))),)
        )
        selections = run(dataset, root, storage)
        assert selections["a"].tolist() == [0] and selections["b"].tolist() == []

        # an empty selection given to a node which reads the structures
        below = Below(
            15, children=(Leaf("a"), Keep(Multiple(2), children=(Leaf("none"),)))
        )
        root = Keep(Multiple(N + 1), children=(below,))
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


def five():
    """Another pipeline, which names the same selection as pipeline()."""
    return Keep(Multiple(5), children=(Leaf("six"),))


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
        monkeypatch.setattr("torchms.data.selection.node.place", computed_again)

        again = run(dataset, pipeline(), storage, file)
        assert again["six"].tolist() == [18, 24]

    def test_the_file_is_next_to_the_dataset_by_default(self, tmp_path, mp20):
        made = pipeline().select(mp20, config=config("file"))

        file = Selections.default_file(mp20, pipeline().digest())
        assert file == str(tmp_path / f"mp-20.selections.{pipeline().digest()}.json")
        assert Selections.load(file).names() == ["even", "low", "six"]
        assert made["six"].tolist() == [18, 24]

    def test_one_file_per_pipeline(self, tmp_path, mp20, monkeypatch):
        pipeline().select(mp20, config=config("file"))
        five().select(mp20, config=config("file"))

        assert len(files(tmp_path)) == 2

        # switching back: each pipeline reads its own file
        monkeypatch.setattr(Keep, "assign", computed_again)
        monkeypatch.setattr("torchms.data.selection.node.place", computed_again)

        assert pipeline().select(mp20, config=config("file"))["six"].tolist() == [
            18,
            24,
        ]
        assert five().select(mp20, config=config("file"))["six"].tolist() == [
            0,
            5,
            10,
            15,
            20,
            25,
        ]

    def test_an_edited_pipeline_gets_a_new_file(self, tmp_path, mp20):
        pipeline().select(mp20, config=config("file"))
        before = {name: (tmp_path / name).read_text() for name in files(tmp_path)}

        edited = dataclasses.replace(pipeline(), condition=Multiple(4))
        assert edited.select(mp20, config=config("file"))["even"].tolist() == list(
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
        assert Keep(Multiple(2), children=(Leaf("x"),)).digest() != (
            Keep(Multiple(2), children=(Leaf("y"),)).digest()
        )
        assert Keep(Multiple(2), children=(Leaf("x"),)).digest() != (
            Keep(AtLeast(2.0), children=(Leaf("x"),)).digest()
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
        assert sorted(saved.code) == sorted({__name__, "torchms.data.selection.node"})

    def test_a_class_defined_in_a_function_is_cached(self, dataset, storage, tmp_path):
        @dataclass(frozen=True)
        class Local(Multiple):
            pass

        file = tmp_path / "selections.json"
        made = run(dataset, Keep(Local(3), children=(Leaf("a"),)), storage, file)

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

    def test_the_version_of_a_module_in_git(self):
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()

        # the commit, and a hash of the changes not committed yet if any
        assert Node.version("torchms.data.selection.node").split("+")[0] == head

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
    """Where Node.select keeps the selections when it is given no file."""

    @pytest.fixture(autouse=True)
    def cache(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TORCHMS_CACHE", str(tmp_path / "cache"))
        return tmp_path / "cache"

    def test_a_subset_has_a_file_of_its_rows(self, tmp_path, mp20, monkeypatch):
        part = mp20.subset([1, 4, 7, 10, 13, 16, 19, 22, 25])
        made = pipeline().select(part, config=config("file"))

        (name,) = files(tmp_path)
        assert name.startswith("mp-20.rows-") and pipeline().digest() in name

        # the same rows: taken from the file
        monkeypatch.setattr(Keep, "assign", computed_again)
        monkeypatch.setattr(Below, "assign", computed_again)
        again = pipeline().select(
            mp20.subset([1, 4, 7, 10, 13, 16, 19, 22, 25]), config=config("file")
        )
        assert again.routes() == made.routes()
        for selection in made.names():
            assert again[selection].tolist() == made[selection].tolist()

    def test_a_part_has_a_file_of_its_rows(self, tmp_path, mp20):
        small = Keep(Filter(maximum={"number": 14.0}), children=(Leaf("small"),))
        part = small.select(mp20, cache=False, device="cpu").subset("small")
        pipeline().select(part, config=config("file"))
        pipeline().select(part, config=config("file"))

        assert len(files(tmp_path)) == 1

    def test_other_rows_have_another_file(self, tmp_path, mp20):
        for rows in ([0, 1, 2, 3], [0, 1, 2, 4], [3, 2, 1, 0]):
            pipeline().select(mp20.subset(rows), config=config("file"))

        assert len(files(tmp_path)) == 3

    def test_in_memory_nothing_is_kept(self, structures, tmp_path, cache, monkeypatch):
        monkeypatch.chdir(tmp_path)
        before = sorted(tmp_path.iterdir())

        made = pipeline().select(InMemoryDataset(structures), config=config("ram"))

        assert made["six"].tolist() == [18, 24]
        assert Selections.default_file(InMemoryDataset(structures), "digest") is None
        assert sorted(tmp_path.iterdir()) == before

    def test_a_file_of_hugging_face_goes_to_the_cache(
        self, tmp_path, cache, structures
    ):
        snapshot = tmp_path / "hub" / "datasets--org--name" / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        HDF5Dataset.from_structures(snapshot / "all.hdf5", structures)

        pipeline().select(HDF5Dataset(snapshot / "all.hdf5"), config=config("file"))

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
            pipeline().select(
                HDF5Dataset(directory / "mp-20.hdf5"), config=config("file")
            )
        finally:
            directory.chmod(0o755)

        assert files(directory) == []
        (local,) = (cache / "selections" / "local").iterdir()
        assert files(local) == [f"mp-20.selections.{pipeline().digest()}.json"]

    def test_a_path_goes_next_to_its_file(self, tmp_path, mp20):
        made = pipeline().select(tmp_path / "mp-20.hdf5", config=config("file"))

        assert files(tmp_path) == [f"mp-20.selections.{pipeline().digest()}.json"]
        assert made["six"].tolist() == [18, 24]
        assert made.subset("six").indices.tolist() == [18, 24]

        # a string too
        again = pipeline().select(str(tmp_path / "mp-20.hdf5"), config=config("file"))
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

        made = pipeline().select("mp-20", config=config("file"))

        assert calls == [("materials-toolkits/mp-20", "all.hdf5", "dataset", {})]
        assert made["six"].tolist() == [18, 24]
        assert files(cache / "selections" / "org--mp-20" / "abc123") == [
            f"all.selections.{pipeline().digest()}.json"
        ]
        assert numbers(made.subset("six")[:2]).tolist() == [18, 24]

    def test_an_unknown_name(self):
        with pytest.raises(KeyError, match="unknown dataset"):
            pipeline().select("nothing", config=config("file"))


class TestKeep:
    """Keep and its conditions: the one node which drops structures."""

    def test_the_repr_has_the_settings_which_changed(self):
        node = Keep(Filter(max_atoms=64, maximum={"total_energy": 0.0}))

        assert repr(node) == "Keep(Filter(max_atoms=64, maximum={'total_energy': 0.0}))"
        assert repr(Keep(Filter())) == "Keep(Filter())"

    def test_the_structures_which_pass_the_condition(self, dataset, storage):
        condition = Filter(maximum={"number": 20}, periodic=True)
        selections = run(dataset, Keep(condition, children=(Leaf("a"),)), storage)

        every = dataset[torch.arange(len(dataset))]
        kept = condition(every).nonzero().squeeze(1)
        assert selections["a"].tolist() == kept.tolist() == list(range(0, 21, 2))

    def test_equal_conditions_have_one_digest(self):
        def node(condition):
            return Keep(condition, children=(Leaf("a"),))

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
            Keep(condition, children=(Leaf("a"),))

    def test_a_dataclass_which_is_not_frozen(self):
        @dataclass
        class Mutable:
            def __call__(self, structures):
                return numbers(structures) > 3

        with pytest.raises(TypeError, match="frozen dataclass"):
            Keep(Mutable())

    def test_one_child(self):
        with pytest.raises(ValueError, match="one child, not 2"):
            Keep(Filter(), children=(Leaf("a"), Leaf("b")))

    def test_the_code_of_the_condition_is_tracked(self):
        assert Keep(Multiple(2), children=(Leaf("a"),)).modules() == {
            "torchms.data.selection.node",
            __name__,
        }
        assert "torchms.data.filters" in Keep(Filter(), children=(Leaf("a"),)).code()

    def test_yaml_with_tuples_and_dictionaries(self, tmp_path):
        root = Keep(
            Filter(
                elements=(1, 6, 8),
                exclude_elements=(16,),
                maximum={"total_energy": 0.0},
                known=("band_gap",),
            ),
            children=(CoreMofVariant("ncr", children=(Leaf("a"),)),),
        )
        root.save(tmp_path / "pipeline.yaml")

        written = yaml.safe_load((tmp_path / "pipeline.yaml").read_text())
        condition = written["torchms.data.selection.node.Keep"]["condition"]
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
        assert content["version"] == 2

        loaded = Selections.load(file, N)
        for name in made.names():
            assert torch.equal(loaded[name], made[name])
            assert loaded.selections[name].steps == made.selections[name].steps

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
        assert yaml.safe_load(file.read_text()) == {
            keep: {
                "condition": {multiple: {"k": 2}},
                "children": [
                    {
                        "torchms.data.selection.node.Branch": {
                            "children": [
                                "even",
                                {
                                    below: {
                                        "limit": 15,
                                        "children": [
                                            "low",
                                            {
                                                keep: {
                                                    "condition": {multiple: {"k": 3}},
                                                    "children": ["six"],
                                                }
                                            },
                                        ],
                                    }
                                },
                            ]
                        }
                    }
                ],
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
        assert node == Keep(AtLeast(3.0), children=(Leaf("a"),))
        assert isinstance(node.condition.minimum, float)

        with pytest.raises(InvalidConfig, match="must be int, found float"):
            Node.from_mapping(keep(Multiple, {"k": 2.5}))
        with pytest.raises(InvalidConfig, match=r"unknown fields \['j'\]"):
            Node.from_mapping(keep(Multiple, {"k": 2, "j": 1}))
        with pytest.raises(InvalidConfig, match=r"missing fields \['k'\]"):
            Node.from_mapping(keep(Multiple, {}))

    def test_the_place_of_an_error_is_named(self):
        branch = {"torchms.data.selection.Branch": {"children": ["a", {"x": 1}]}}

        with pytest.raises(InvalidConfig, match=r"pipeline.children\[1\]"):
            Node.from_mapping(branch)

    @pytest.mark.parametrize(
        "value, message",
        [
            ({"a": 1, "b": 2}, "one class of node"),
            (3, "one class of node"),
            ({"torchms.data.nothing.Node": {}}, "is not a class"),
            ({"torchms.data.selection.Nothing": {}}, "is not a class"),
            ({"torchms.data.selection.Selections": {}}, "is not a Node"),
            ({"torchms.data.selection.Branch": {"children": "a"}}, "must be a list"),
            ({"torchms.data.selection.Keep": {"condition": 3}}, "one class of"),
            (
                {"torchms.data.selection.Keep": {"condition": {"math.pi": {}}}},
                "is not a class",
            ),
            (
                {"torchms.data.selection.Keep": {"condition": {"pathlib.Path": {}}}},
                "is not a dataclass",
            ),
            (
                {"torchms.data.selection.Leaf": {"name": "a", "children": ["b"]}},
                "no children",
            ),
        ],
    )
    def test_what_is_not_a_pipeline(self, value, message):
        with pytest.raises(InvalidConfig, match=message):
            Node.from_mapping(value)

    def test_the_long_form_of_a_leaf(self):
        leaf = {"torchms.data.selection.Leaf": {"name": "a"}}

        assert Node.from_mapping(leaf) == Leaf("a")

    def test_a_class_defined_in_a_function_is_not_saved(self, tmp_path):
        @dataclass(frozen=True)
        class Local:
            def __call__(self, structures):
                return numbers(structures) > 0

        with pytest.raises(ValueError, match="defined in a function"):
            Keep(Local(), children=(Leaf("a"),)).save(tmp_path / "pipeline.yaml")


def train_val_test(fractions=(0.8, 0.1, 0.1), seed=0):
    return Split(fractions, seed, children=(Leaf("train"), Leaf("val"), Leaf("test")))


class TestSplit:
    def test_every_structure_in_one_part(self, dataset, storage):
        selections = run(dataset, train_val_test(), storage)

        sizes = [len(selections[name]) for name in ("train", "val", "test")]
        assert sizes == [24, 3, 3]

        together = torch.cat([selections[name] for name in selections.names()])
        assert sorted(together.tolist()) == list(range(N))

    @pytest.mark.parametrize(
        "fractions", [(0.8, 0.1, 0.1), (0.5, 0.5), (1.0,), (0.3, 0.3, 0.3, 0.1)]
    )
    @pytest.mark.parametrize("n", [0, 1, 10, 37, 1000])
    def test_the_parts(self, n, fractions):
        parts = Split(fractions, seed=3).parts(n)

        assert len(parts) == len(fractions)
        assert torch.cat(parts).sort().values.tolist() == list(range(n))
        for part, fraction in zip(parts, fractions):
            assert abs(len(part) - fraction * n) <= 1
            assert (part[1:] > part[:-1]).all() and part.dtype == torch.int64

    def test_the_parts_of_the_selection(self, dataset, storage):
        selections = run(dataset, train_val_test(), storage)

        for name, part in zip(("train", "val", "test"), train_val_test().parts(N)):
            assert torch.equal(selections[name], part)

    def test_the_structures_are_not_read(self, dataset, storage, monkeypatch):
        monkeypatch.setattr(Node, "dispatch", computed_again)

        assert len(run(dataset, train_val_test(), storage)["train"]) == 24

    def test_a_split_of_a_selection(self, dataset, storage):
        root = Keep(Multiple(3), children=(train_val_test((0.5, 0.3, 0.2)),))
        selections = run(dataset, root, storage)

        # the 10 multiples of 3 are split, as 10 positions are
        multiples = torch.arange(0, N, 3)
        parts = Split((0.5, 0.3, 0.2)).parts(10)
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
        assert Split((0.5, 0.5), seed=1).parts(100)[0].tolist() != list(range(50))

    @pytest.mark.parametrize(
        "fractions, message",
        [
            ((), "positive"),
            ((1.5, -0.5), "positive"),
            ((1.0, 0.0), "positive"),
            ((0.5, 0.4), "sum to 1"),
            ((0.7, 0.7), "sum to 1"),
        ],
    )
    def test_wrong_fractions(self, fractions, message):
        with pytest.raises(ValueError, match=message):
            Split(fractions)

    def test_one_child_per_fraction(self):
        with pytest.raises(ValueError, match="must have 2 children, not 3"):
            train_val_test((0.5, 0.5))

    def test_saved_and_loaded(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        train_val_test(seed=3).save(file)

        assert yaml.safe_load(file.read_text()) == {
            "torchms.data.selection.split.Split": {
                "fractions": [0.8, 0.1, 0.1],
                "seed": 3,
                "children": ["train", "val", "test"],
            }
        }
        assert Node.load(file) == train_val_test(seed=3)

    def test_a_loaded_split_is_checked(self):
        value = {
            "torchms.data.selection.Split": {
                "fractions": [0.5, 0.5],
                "children": ["train", "val", "test"],
            }
        }

        with pytest.raises(InvalidConfig, match="2 children, not 3"):
            Node.from_mapping(value)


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
    return StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))


class TestByProperty:
    def test_the_published_split(self, merged, storage):
        selections = run(merged, standard_split(), storage)

        for part, name in enumerate(("train", "val", "test")):
            assert selections[name].tolist() == list(range(part, N, 3))

    def test_after_a_filter(self, merged, storage):
        selections = run(
            merged, Keep(Multiple(2), children=(standard_split(),)), storage
        )

        # the even numbers, in the part of their number
        assert selections["train"].tolist() == [0, 6, 12, 18, 24]
        assert selections["val"].tolist() == [4, 10, 16, 22, 28]
        assert selections["test"].tolist() == [2, 8, 14, 20, 26]

    def test_values_of_the_children(self, merged, storage):
        root = Keep(
            Multiple(2),
            children=(
                ByProperty(
                    "split", (2.0, 0.0, 1.0), children=standard_split().children
                ),
            ),
        )
        selections = run(merged, root, storage)

        assert selections["train"].tolist() == [2, 8, 14, 20, 26]

    def test_another_property(self, dataset, storage):
        root = Below(
            3,
            children=(
                ByProperty(
                    "number",
                    (0.0, 2.0, 1.0),
                    children=(Leaf("zero"), Leaf("two"), Leaf("one")),
                ),
                Leaf("rest"),
            ),
        )
        selections = run(dataset, root, storage)

        assert [selections[name].tolist() for name in ("zero", "one", "two")] == [
            [0],
            [1],
            [2],
        ]

    def test_a_value_without_a_child(self, merged, storage):
        root = StandardSplit(children=(Leaf("train"), Leaf("val")))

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

    def test_one_child_per_value(self):
        with pytest.raises(ValueError, match="must have 2 children, not 3"):
            ByProperty("split", (0.0, 1.0), children=standard_split().children)

        value = {
            "torchms.data.selection.ByProperty": {
                "name": "split",
                "values": [0, 1],
                "children": ["train", "val", "test"],
            }
        }
        with pytest.raises(InvalidConfig, match="2 children, not 3"):
            Node.from_mapping(value)

    def test_saved_and_loaded(self, tmp_path):
        file = tmp_path / "pipeline.yaml"
        standard_split().save(file)

        assert yaml.safe_load(file.read_text()) == {
            "torchms.data.selection.property.StandardSplit": {
                "name": "split",
                "values": None,
                "children": ["train", "val", "test"],
            }
        }
        assert Node.load(file) == standard_split()

        short = {"torchms.data.selection.StandardSplit": {"children": ["a", "b"]}}
        assert Node.from_mapping(short) == StandardSplit(
            children=(Leaf("a"), Leaf("b"))
        )

        loaded = Node.from_mapping(
            {"torchms.data.selection.ByProperty": {"name": "x", "values": [1, 2]}}
        )
        assert loaded.values == (1.0, 2.0)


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
        selections = run(published, Unique(children=(Leaf("unique"),)), storage)

        assert selections["unique"].tolist() == list(range(0, N, 2))

    def test_a_variant(self, published, storage):
        root = CoreMofVariant("fsr", children=(Leaf("fsr"),))

        assert run(published, root, storage)["fsr"].tolist() == list(range(1, N, 4))

    def test_every_variant(self, published, storage):
        root = Branch(
            children=tuple(
                CoreMofVariant(name, children=(Leaf(name),))
                for name in CoreMofVariant.VARIANTS
            )
        )
        selections = run(published, root, storage)

        for value, name in enumerate(CoreMofVariant.VARIANTS):
            assert selections[name].tolist() == list(range(value, N, 4))

    def test_an_unknown_variant(self):
        with pytest.raises(ValueError, match="unknown variant"):
            CoreMofVariant("xyz")
        with pytest.raises(InvalidConfig, match="unknown variant"):
            Node.from_mapping(
                {CoreMofVariant.import_path(): {"variant": "xyz", "children": ["a"]}}
            )

    def test_one_child(self):
        with pytest.raises(ValueError, match="one child, not 2"):
            Unique(children=(Leaf("a"), Leaf("b")))
        with pytest.raises(ValueError, match="one child, not 2"):
            CoreMofVariant("asr", children=(Leaf("a"), Leaf("b")))

    def test_without_the_property(self, dataset, storage):
        with pytest.raises(ValueError, match='no property "unique"'):
            run(dataset, Unique(children=(Leaf("unique"),)), storage)
        with pytest.raises(ValueError, match='no property "variant"'):
            run(dataset, CoreMofVariant("asr", children=(Leaf("asr"),)), storage)

    def test_yaml(self, tmp_path):
        root = Branch(
            children=(
                Unique(children=(Leaf("unique"),)),
                CoreMofVariant("ncr", children=(Leaf("ncr"),)),
            )
        )
        root.save(tmp_path / "pipeline.yaml")
        text = (tmp_path / "pipeline.yaml").read_text()

        assert "torchms.data.selection.property.CoreMofVariant" in text
        assert "variant: ncr" in text
        assert Node.load(tmp_path / "pipeline.yaml") == root


class TestBound:
    """Selections bound to their dataset give its parts, named after them."""

    def test_the_part_of_a_selection(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"

        for _ in range(2):  # computed, then read from the file
            selections = run(dataset, pipeline(), storage, file)
            six = selections.subset("six")

            assert type(six) is type(dataset)
            assert numbers(six[:]).tolist() == selections["six"].tolist() == [18, 24]

    def test_named_after_the_selection(self, dataset, storage):
        selections = run(dataset, pipeline(), storage)
        low = selections.subset("low")

        if storage == "ram":
            assert low.sources == ("low",)
        else:
            assert low.name == "low"
            # kept by what makes another dataset of it
            assert low.subset([0]).name == "low"
            assert low.with_transform(None).name == "low"
            assert InMemoryDataset.from_hdf5(low).sources == ("low",)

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
        selections = pipeline().select(together, cache=False, device="cpu")

        assert selections.subset("six").sources == ("a", "b")

    def test_read_from_a_file_alone(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        run(dataset, pipeline(), storage, file)
        loaded = Selections.load(file)

        with pytest.raises(ValueError, match="not bound to a dataset"):
            loaded.subset("six")

        assert numbers(loaded.bind(dataset).subset("six")[:]).tolist() == [18, 24]

        with pytest.raises(ValueError, match=f"{N} structures, not 2"):
            loaded.bind(dataset.subset([0, 1]))

    def test_an_unknown_selection(self, dataset, storage):
        with pytest.raises(KeyError):
            run(dataset, pipeline(), storage).subset("seven")

    def test_the_dataset_is_not_saved_nor_compared(self, dataset, storage, tmp_path):
        file = tmp_path / "selections.json"
        selections = run(dataset, pipeline(), storage, file)

        assert selections.dataset is dataset
        assert "dataset" not in json.loads(file.read_text())
        assert Selections.load(file).dataset is None

        field = next(f for f in dataclasses.fields(Selections) if f.name == "dataset")
        assert not field.compare and not field.repr

    def test_the_parts_given_to_the_loader(self, dataset, storage):
        selections = run(
            dataset, Parity(children=(Leaf("even"), Leaf("odd"), Leaf("all"))), storage
        )

        loader = auto_loader(
            [
                Source(selections.subset("even"), name="even"),
                Source(selections.subset("odd"), name="odd"),
            ],
            LoaderSet(4),
            device="cpu",
        )
        assert loader.dataset.sources == ("even", "odd")

    def test_the_parts_of_a_source_mixed(self, dataset, storage):
        pipeline = Parity(children=(Leaf("even"), Leaf("odd"), Leaf("all")))
        loader = auto_loader(
            Source(dataset, pipeline, name="numbers"),
            LoaderSet(
                4,
                ratio={"numbers/even": 1, "numbers/odd": 3},
                config=LoaderConfig(torch.device("cpu"), "ram", 4, 4, 0, "device", []),
            ),
            device="cpu",
        )

        assert loader.dataset.sources == ("numbers/even", "numbers/odd")
        for batch in loader:
            assert batch.source.tolist() == [0, 1, 1, 1]
            assert (numbers(batch) % 2 == batch.source).all()
