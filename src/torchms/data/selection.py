"""Named selections of the structures of a dataset, made by a pipeline of nodes.

A selection is a set of structures of a dataset: the indices of its structures,
in ascending order. A pipeline makes several named selections in one call.

A pipeline is made of nodes, each one a step of the selections below it: a
node is given a selection and gives each of its children a part of it. Its
method assign says which children each structure goes to, as one mask per
child; a structure can go to several children or to none. A node reads its
selection batch by batch with a DataLoader, and assign is given the
structures of each batch.

The nodes of this module are:

* Filter: one child, the structures which pass a condition (mask);
* Branch: the whole selection to every child, without reading it;
* Split: a random part of the selection to each child, in given fractions,
  without reading it: training, validation and test sets for instance;
* Leaf: no child, names the selection given to it, which Node.select returns.

A new behaviour is a subclass of Node or of Filter, with its own assign.

```python
pipeline = SomeFilter(children=(
    Branch(children=(
        Leaf("filtered"),
        Split((0.8, 0.1, 0.1), children=(Leaf("train"), Leaf("val"), Leaf("test"))),
    )),
))

# kept in mp-20.selections.<digest>.json, next to mp-20.hdf5
selections = pipeline.select(HDF5Dataset("mp-20.hdf5"))
selections["train"]  # indices of structures of the dataset
```

The pipeline is computed node by node: a node goes through all the structures
of its selection before its children are computed. The structures are read as
auto_loader reads them (see LoaderConfig): the dataset is put once on the GPU
or in RAM if it fits there, read from its file by workers otherwise.

Composition of indices: every selection holds positions in the dataset given
to Node.select. assign only gives masks, one column per structure of the
selection of the node in its order; Node.evaluate turns them into positions in
the selection and composes them with it, as indices[local]. A node never sees
nor composes indices, so a node deep in the pipeline is written as if it were
given a whole dataset.

The selections of a pipeline are kept in a JSON file of their own, next to the
file of the dataset by default: mp-20.selections.<digest>.json, where the
digest is a hash of the routes of the pipeline (see Node.routes, Node.digest).
Pipelines switched between experiments have files of their own, and a
pipeline which changes gets a new file. The file is saved with the pipeline
and the version of its code (see Node.code): the selections are computed again
when the code changed, a commit or a change not committed yet.

A pipeline is saved to a YAML file and loaded from it (Node.save, Node.load).
Each node is written as the import path of its class, with its settings and
its children; a leaf is written as its name:

```yaml
myproject.nodes.MaxAtoms:
  max_atoms: 20
  children:
    - torchms.data.selection.Branch:
        children:
          - filtered
          - torchms.data.selection.Split:
              fractions: [0.8, 0.1, 0.1]
              seed: 0
              children: [train, val, test]
```

Loading a pipeline imports the modules it names: load trusted files only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import subprocess
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import torch
import yaml
from jaxtyping import Bool, Int
from torch.utils.data import DataLoader

from torchms.config import InvalidConfig, _build
from torchms.data.auto import LoaderConfig, detect_config, detect_hardware, place
from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.memory import InMemoryDataset
from torchms.data.split import split_indices

Dataset = HDF5Dataset | InMemoryDataset


@dataclass(frozen=True)
class Selection:
    """Some structures of a dataset, and the nodes which selected them.

    A selection is given to a node of a pipeline, and the selection of a leaf
    is returned by Node.select.

    Attributes:
        indices: Positions of the structures in the dataset given to
            Node.select, on the CPU, in ascending order without duplicates,
            shape (n,).
        steps: Its route: the nodes from the first node of the pipeline to
            the selection, the key of each node and of the child taken, see
            Node.key. Two selections of the same dataset made by the same
            steps are the same.
    """

    indices: Int[torch.Tensor, "n"]
    steps: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class Node(ABC):
    """A node of a pipeline: gives a part of its selection to each child.

    A subclass is a frozen dataclass whose fields are its settings, and which
    defines assign, or evaluate for a node which reads nothing (Branch, Leaf).
    Its repr, without its children, says what it does and is
    saved with the selections it makes (see Selection.steps): a field which
    does not change what assign gives is declared with repr=False.

    The selection is read batch by batch, in its order, and given to assign.

    Args:
        children: The nodes the parts of the selection are given to, in the
            order of the rows of assign.
    """

    children: tuple[Node, ...] = field(default=(), kw_only=True, repr=False)

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        """Which children the structures of a batch go to.

        Defined by every subclass which does not override evaluate.

        Args:
            structures: The structures of a batch, on the device of the
                configuration of Node.select.

        Returns:
            One row per child: True where a structure goes to the child, on
            any device. A structure can go to several children or to none.
        """
        raise NotImplementedError(f"{type(self).__name__} must define assign")

    def key(self, child: int) -> str:
        """What the part of the node given to a child is, saved with it."""
        return f"{self!r}[{child}]"

    def child_steps(self, steps: tuple[str, ...], child: int) -> tuple[str, ...]:
        """Steps of the part given to a child: the steps of the node and its key.

        Used by routes and by evaluate, which then agree.

        Args:
            steps: Steps from the root to this node.
            child: Index of the child.
        """
        return steps + (self.key(child),)

    def named(  # pylint: disable=unused-argument
        self, steps: tuple[str, ...]
    ) -> dict[str, tuple[str, ...]]:
        """Selections named by the node itself, with their steps: none."""
        return {}

    def routes(self, steps: tuple[str, ...] = ()) -> dict[str, tuple[str, ...]]:
        """The route of each selection below the node, without computing it.

        A route is the steps from the first node of the pipeline to a named
        selection: the ones evaluate gives it, which the cache compares.

        Args:
            steps: Steps from the root to this node.

        Returns:
            The steps from the root to each selection, by name.

        Raises:
            ValueError: If two selections have the same name.
        """
        merged = self.named(steps)
        for index, child in enumerate(self.children):
            below = child.routes(self.child_steps(steps, index))

            repeated = sorted(merged.keys() & below.keys())
            if len(repeated) > 0:
                raise ValueError(f"names given to several selections: {repeated}")

            merged = {**merged, **below}

        return merged

    def dispatch(
        self, dataset: Dataset, config: LoaderConfig, selection: Selection
    ) -> Bool[torch.Tensor, "n_children n"]:
        """Dispatch the structures of the selection to the children, with assign.

        Args:
            dataset: The dataset given to Node.select, where config puts it.
            config: How the dataset is read.
            selection: The selection of the node.

        Returns:
            One row per child, one column per structure of the selection, on
            the CPU.

        Raises:
            ValueError: If assign does not give one row per child and one
                column per structure.
        """
        # the structures of the selection in its order: the columns of the
        # masks of the batches, put end to end, are the ones of the selection
        loader = DataLoader(
            dataset,
            batch_size=config.loader_batch_size,
            sampler=selection.indices.tolist(),
            num_workers=config.num_workers if config.storage == "file" else 0,
        )

        masks = [torch.zeros(len(self.children), 0, dtype=torch.bool)]
        for structures in loader:
            structures = structures.to(config.device)
            masks.append(
                self.checked(self.assign(structures), len(structures.num_atoms))
            )

        return torch.cat(masks, dim=1)

    def checked(
        self, mask: torch.Tensor, n_struct: int
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        """A mask given by assign, checked, on the CPU."""
        if mask.dtype != torch.bool or mask.shape != (len(self.children), n_struct):
            raise ValueError(
                f"{self!r} must assign a boolean mask of shape "
                f"({len(self.children)}, {n_struct}), one row per child, "
                f"not {mask.dtype} {tuple(mask.shape)}"
            )

        return mask.cpu()

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        selection: Selection,
    ) -> dict[str, Selection]:
        """Selections named below the node, computed recursively.

        Args:
            dataset: The dataset given to Node.select, where config puts it.
            config: How the dataset is read.
            selection: The selection given to the node.

        Returns:
            The selections named below the node, by name.
        """
        masks = self.dispatch(dataset, config, selection)

        # the children of the node, not its structures: a few at most
        results: dict[str, Selection] = {}
        for index, child in enumerate(self.children):
            # positions in the selection, to positions in the dataset: the
            # mask keeps the order, the indices of the child stay ascending
            local = masks[index].nonzero().squeeze(1)
            part = Selection(
                selection.indices[local], self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, part))

        return results

    def select(
        self,
        dataset: Dataset,
        cache: str | os.PathLike | bool = True,
        *,
        config: LoaderConfig | None = None,
        batch_size: int = 4096,
        device: torch.device | str | None = None,
    ) -> Selections:
        """Make the selections of the pipeline which starts at this node.

        The selections are kept in a JSON file of the pipeline, next to the
        file of the dataset by default (see Selections.default_file). When it
        has them, made by the same code (see code), they are read from it and
        the dataset is not even loaded. Otherwise they are computed, and the
        file is written.

        Args:
            dataset: The dataset given to the node. Its transform is not
                applied to the structures given to the nodes.
            cache: The JSON file of the selections. True for the one of the
                pipeline next to the file of the dataset, False to compute
                without file.
            config: How the dataset is read, see auto_loader: where it lives,
                the size of the batches given to the nodes, their device and
                the workers of a file. Detected by default.
            batch_size: Number of structures of the batches given to the
                nodes, at least, when the configuration is detected.
            device: Device of the batches given to the nodes when the
                configuration is detected. The GPU if there is one by default.

        Returns:
            The selections named in the pipeline, by name.

        Raises:
            ValueError: If two selections have the same name, if a node does
                not give one row per child, if cache is True for a dataset
                without its own file, or if the file of the selections is
                the one of another pipeline or of a dataset of another size.
        """
        plain = dataset.with_transform(None)
        num_structures = len(plain)

        # the names are checked before anything is computed
        routes = self.routes()

        file = Selections.default_file(plain, self.digest()) if cache is True else cache
        code = self.code() if file is not False else {}

        if file is not False and os.path.exists(file):
            saved = Selections.load(file, num_structures)
            if saved.routes() != routes:
                raise ValueError(
                    f"{os.fspath(file)} holds the selections of another pipeline"
                )

            if saved.code == code:
                # nothing to compute: the dataset is not loaded
                return saved

        if config is None:
            config = detect_config(plain, batch_size, detect_hardware(device))

        root = Selection(torch.arange(num_structures, dtype=torch.int64))
        made = self.evaluate(place(plain, config), config, root)

        try:
            mapping = self.to_mapping()
        except ValueError:
            # a class defined in a function: the pipeline cannot be written
            mapping = None

        selections = Selections(
            num_structures, {name: made[name] for name in routes}, mapping, code
        )
        if file is not False:
            selections.save(file)

        return selections

    def digest(self) -> str:
        """Short hash of the routes of the pipeline: its identity, in file names.

        The same pipeline has the same digest, in any process; a pipeline
        whose routes change, a node, a setting or the name of a selection, has
        another.

        Examples:
            >>> len(Leaf("a").digest())
            12
        """
        text = json.dumps(self.routes(), sort_keys=True)

        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def modules(self) -> set[str]:
        """Modules of the classes of the nodes of the pipeline.

        Examples:
            >>> Branch(children=(Leaf("a"),)).modules()
            {'torchms.data.selection'}
        """
        found = {type(self).__module__}
        for child in self.children:
            found |= child.modules()

        return found

    def code(self) -> dict[str, str]:
        """Version of the code of the pipeline, by module, see version.

        The modules of its nodes and this module, which computes them.
        """
        return {
            name: Node.version(name) for name in sorted(self.modules() | {__name__})
        }

    @staticmethod
    def version(module: str) -> str:
        """Version of the code of a module.

        The commit of its git repository if git tracks its file, with a hash
        of the changes of the repository not committed yet if there are some:
        "<commit>" or "<commit>+<hash>". A hash of its file otherwise, for a
        script or an installed package: "file <hash>".

        Args:
            module: Name of a module, imported.
        """
        file = getattr(sys.modules.get(module), "__file__", None)
        if file is None:
            return "unknown"

        directory = os.path.dirname(os.path.abspath(file))
        outputs = []
        for arguments in (
            ["ls-files", "--error-unmatch", file],
            ["rev-parse", "HEAD"],
            ["diff", "HEAD"],
        ):
            try:
                done = subprocess.run(
                    ["git", "-C", directory, *arguments],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except FileNotFoundError:
                # git is not installed
                break
            if done.returncode != 0:
                # not in a repository, or not tracked
                break
            outputs.append(done.stdout)

        if len(outputs) == 3:
            commit, changes = outputs[1].strip(), outputs[2]
            if len(changes) == 0:
                return commit

            return f"{commit}+{hashlib.sha256(changes.encode()).hexdigest()[:12]}"

        with open(file, "rb") as source:
            return f"file {hashlib.sha256(source.read()).hexdigest()[:12]}"

    @classmethod
    def import_path(cls) -> str:
        """The path of the class, which a pipeline is saved with.

        Raises:
            ValueError: If the class is defined in a function: it cannot be
                imported back.

        Examples:
            >>> Branch.import_path()
            'torchms.data.selection.Branch'
        """
        if "<locals>" in cls.__qualname__:
            raise ValueError(
                f"{cls.__qualname__} is defined in a function: a pipeline with "
                "it cannot be saved, define it in a module"
            )

        return f"{cls.__module__}.{cls.__qualname__}"

    @staticmethod
    def plain(value: Any) -> Any:
        """A setting of a node as YAML writes it: tuples become lists.

        Examples:
            >>> Node.plain({"elements": (1, 6), "limits": [(0, 1)]})
            {'elements': [1, 6], 'limits': [[0, 1]]}
        """
        if isinstance(value, (tuple, list)):
            return [Node.plain(item) for item in value]

        if isinstance(value, Mapping):
            return {name: Node.plain(item) for name, item in value.items()}

        return value

    def to_mapping(self) -> str | dict[str, Any]:
        """The pipeline which starts at the node, as YAML writes it.

        Examples:
            >>> Branch(children=(Leaf("a"), Leaf("b"))).to_mapping()
            {'torchms.data.selection.Branch': {'children': ['a', 'b']}}
        """
        settings = {
            setting.name: Node.plain(getattr(self, setting.name))
            for setting in dataclasses.fields(self)
            if setting.init and setting.name != "children"
        }

        if len(self.children) > 0:
            settings["children"] = [child.to_mapping() for child in self.children]

        return {self.import_path(): settings}

    @staticmethod
    def imported(path: str, where: str) -> type[Node]:
        """The class of a node, from its import path.

        Args:
            path: Import path of the class, "module.Class".
            where: Where the node is in the pipeline, for the errors.

        Raises:
            InvalidConfig: If there is no such class, or if it is not a node.
        """
        parts = path.split(".")

        # the longest importable prefix is the module, the rest the class
        found: Any = None
        for split in range(len(parts) - 1, 0, -1):
            name = ".".join(parts[:split])
            try:
                found = importlib.import_module(name)
            except ModuleNotFoundError as error:
                # a module missing from the path is tried shorter, a module
                # missing for the module itself is an error of its own
                if error.name is not None and (
                    name == error.name or name.startswith(f"{error.name}.")
                ):
                    continue
                raise

            for attribute in parts[split:]:
                found = getattr(found, attribute, None)
            break

        if not (isinstance(found, type) and issubclass(found, Node)):
            raise InvalidConfig(f'"{where}": {path} is not a node of a pipeline')

        return found

    @staticmethod
    def from_mapping(value: Any, where: str = "pipeline") -> Node:
        """A pipeline from what YAML reads, see to_mapping.

        Args:
            value: The name of a leaf, or a mapping from the import path of
                the class of a node to its settings and its children.
            where: Where the node is in the pipeline, for the errors.

        Raises:
            InvalidConfig: If a node is not written as one class and its
                settings, if a class is not a node, or if its settings are not
                the fields of the class.

        Examples:
            >>> mapping = {"torchms.data.selection.Branch": {"children": ["a"]}}
            >>> Node.from_mapping(mapping)
            Branch()
            >>> Node.from_mapping(mapping).children
            (Leaf(name='a'),)
        """
        if isinstance(value, str):
            return Leaf(value)

        if not isinstance(value, Mapping) or len(value) != 1:
            raise InvalidConfig(
                f'"{where}" must be the name of a leaf, or one class of node '
                "with its settings"
            )

        ((path, settings),) = value.items()
        cls = Node.imported(path, where)

        settings = dict(settings or {})
        written = settings.pop("children", [])
        if not isinstance(written, list):
            raise InvalidConfig(f'"{where}.children" must be a list')

        children = tuple(
            Node.from_mapping(child, f"{where}.children[{index}]")
            for index, child in enumerate(written)
        )

        try:
            node = _build(cls, settings, where)
            return dataclasses.replace(node, children=children)
        except (TypeError, ValueError) as error:
            raise InvalidConfig(f'"{where}": {error}') from error

    def save(self, file: str | os.PathLike) -> None:
        """Write the pipeline which starts at the node to a YAML file.

        The file is written next to it then moved: it is never left half
        written.
        """
        temporary = f"{os.fspath(file)}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as output:
            yaml.safe_dump(self.to_mapping(), output, sort_keys=False)
        os.replace(temporary, file)

    @staticmethod
    def load(file: str | os.PathLike) -> Node:
        """Read a pipeline from a YAML file written by save.

        Raises:
            InvalidConfig: If the file is not a pipeline, see from_mapping.
        """
        with open(file, "r", encoding="utf-8") as source:
            return Node.from_mapping(yaml.safe_load(source))


@dataclass(frozen=True)
class Leaf(Node):
    """Name the selection given to the node: a selection Node.select returns.

    Examples:
        >>> Leaf("train").routes()
        {'train': ()}
    """

    name: str

    def __post_init__(self):
        if len(self.name) == 0:
            raise ValueError("a selection must have a name")

        if len(self.children) > 0:
            raise ValueError("a leaf has no children")

    def named(self, steps: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
        return {self.name: steps}

    def to_mapping(self) -> str | dict[str, Any]:
        return self.name

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        selection: Selection,
    ) -> dict[str, Selection]:
        return {self.name: selection}


@dataclass(frozen=True)
class Branch(Node):
    """Give the whole selection to every child, without reading it.

    A selection which is named and cut again is a branch of a leaf and of the
    node which cuts it.

    The selection is given as it is: a branch computes nothing, and is not
    one of the steps of the selections below it. Adding a child to a branch,
    or changing their order, does not change the selections of the others.

    Examples:
        >>> Branch(children=(Leaf("a"), Leaf("b"))).routes(("x",))
        {'a': ('x',), 'b': ('x',)}
    """

    def child_steps(self, steps: tuple[str, ...], child: int) -> tuple[str, ...]:
        return steps

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        selection: Selection,
    ) -> dict[str, Selection]:
        results: dict[str, Selection] = {}
        for index, child in enumerate(self.children):
            # the same indices, not copied
            part = Selection(
                selection.indices, self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, part))

        return results


@dataclass(frozen=True)
class Split(Node):
    """Cut the selection at random in parts of given fractions, one per child.

    The structures are not read: the parts depend only on the number of
    structures of the selection, the fractions and the seed, see
    split_indices. Every structure of the selection goes to one child and
    only one; the last child takes what the rounding of the others leaves.

    Attributes:
        fractions: Share of the selection given to each child, in their
            order: positive numbers which sum to 1.
        seed: Seed of the random order of the structures.

    Examples:
        >>> split = Split((0.8, 0.2), children=(Leaf("train"), Leaf("test")))
        >>> split.routes()["test"]
        ('Split(fractions=(0.8, 0.2), seed=0)[1]',)
    """

    fractions: tuple[float, ...]
    seed: int = 0

    def __post_init__(self):
        # checks the fractions, on a selection without structures
        split_indices(0, self.fractions, self.seed)

        # a split is built without its children when it is loaded, see
        # Node.from_mapping, and given them after
        if self.children and len(self.children) != len(self.fractions):
            raise ValueError(
                f"a split of {len(self.fractions)} fractions must have "
                f"{len(self.fractions)} children, not {len(self.children)}"
            )

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        selection: Selection,
    ) -> dict[str, Selection]:
        # positions in the selection, in ascending order
        parts = split_indices(len(selection), self.fractions, self.seed)

        results: dict[str, Selection] = {}
        for index, (child, local) in enumerate(zip(self.children, parts)):
            part = Selection(
                selection.indices[local], self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, part))

        return results


@dataclass(frozen=True)
class Filter(Node):
    """Keep the structures which pass a condition: one child.

    A subclass gives the condition, mask, on the structures of a batch.
    """

    @abstractmethod
    def mask(self, structures: Structures) -> Bool[torch.Tensor, "n_struct"]:
        """Mask of the structures of a batch which are kept."""

    def assign(self, structures: Structures) -> Bool[torch.Tensor, "1 n_struct"]:
        return self.mask(structures).unsqueeze(0)


@dataclass(frozen=True)
class Selections:
    """Named selections of a dataset.

    Attributes:
        num_structures: Number of structures of the dataset.
        selections: The selections by name.
        pipeline: The pipeline which made them, as Node.to_mapping writes it,
            None if it is not known or cannot be written.
        code: Version of the code of the pipeline, see Node.code.
        FORMAT: What a file of selections says it is.
        VERSION: Version of the layout of the file.
    """

    num_structures: int
    selections: dict[str, Selection]
    pipeline: str | dict[str, Any] | None = None
    code: dict[str, str] = field(default_factory=dict)

    FORMAT: ClassVar[str] = "torchms-selections"
    VERSION: ClassVar[int] = 2

    def __getitem__(self, name: str) -> Int[torch.Tensor, "n"]:
        """Indices of the structures of a selection, in the dataset."""
        return self.selections[name].indices

    def __contains__(self, name: str) -> bool:
        return name in self.selections

    def names(self) -> list[str]:
        """Names of the selections."""
        return list(self.selections)

    def routes(self) -> dict[str, tuple[str, ...]]:
        """The steps of each selection, by name: the ones of Node.routes."""
        return {name: selection.steps for name, selection in self.selections.items()}

    @staticmethod
    def default_file(dataset: Dataset, digest: str) -> str:
        """The file of the selections of a pipeline, next to the file of a dataset.

        Args:
            dataset: The dataset, read from its own file.
            digest: The digest of the pipeline, see Node.digest.

        Examples:
            >>> import tempfile
            >>> from torchms.data.batching import Structures
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     file = os.path.join(directory, "mp-20.hdf5")
            ...     HDF5Dataset.from_structures(file, Structures.diamond())
            ...     dataset = HDF5Dataset(file)
            ...     os.path.basename(Selections.default_file(dataset, "3f9a1c0b7e2d"))
            'mp-20.selections.3f9a1c0b7e2d.json'

        Raises:
            ValueError: If the dataset has no file of its own: it is in
                memory, or it is some of the structures of its file.
        """
        if not isinstance(dataset, HDF5Dataset) or dataset.indices is not None:
            raise ValueError(
                "the selections of a dataset in memory, or of a subset of a "
                "file, have no file by default: give cache a file, or False"
            )

        stem = os.path.splitext(dataset.hdf5_file)[0]

        return f"{stem}.selections.{digest}.json"

    def save(self, file: str | os.PathLike) -> None:
        """Write the selections to a JSON file, replacing it.

        The file is written next to it then moved: it is never left half
        written.
        """
        content = {
            "format": self.FORMAT,
            "version": self.VERSION,
            "num_structures": self.num_structures,
            "pipeline": self.pipeline,
            "code": self.code,
            "selections": {
                name: {
                    "steps": list(selection.steps),
                    "indices": selection.indices.tolist(),
                }
                for name, selection in self.selections.items()
            },
        }

        # one per process: two processes can write the same file
        temporary = f"{os.fspath(file)}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as output:
            json.dump(content, output)
        os.replace(temporary, file)

    @classmethod
    def load(
        cls, file: str | os.PathLike, num_structures: int | None = None
    ) -> Selections:
        """Read the selections of a JSON file written by save.

        Args:
            file: The file.
            num_structures: Number of structures of the dataset, to check that
                the selections were made for it.

        Raises:
            ValueError: If the file is not a file of selections, if it was
                made for a dataset of another size, or if the indices of a
                selection are not structures of the dataset in ascending
                order without duplicates.
        """
        with open(file, "r", encoding="utf-8") as source:
            content = json.load(source)

        if content.get("format") != cls.FORMAT or content.get("version") != cls.VERSION:
            raise ValueError(
                f"{os.fspath(file)} is not a file of selections of version "
                f"{cls.VERSION}"
            )

        size = int(content["num_structures"])
        if num_structures is not None and size != num_structures:
            raise ValueError(
                f"the selections of {os.fspath(file)} are the ones of a dataset "
                f"of {size} structures, not {num_structures}"
            )

        selections = {}
        for name, saved in content["selections"].items():
            indices = torch.tensor(saved["indices"], dtype=torch.int64)

            # the indices of a selection, as save writes them: structures of
            # the dataset in ascending order, without duplicates
            if indices.dim() != 1:
                raise ValueError(f'selection "{name}": indices must be a list')
            if len(indices) > 0 and (int(indices[0]) < 0 or int(indices[-1]) >= size):
                raise ValueError(
                    f'selection "{name}": indices must be between 0 and {size}'
                )
            if bool((indices[1:] <= indices[:-1]).any()):
                raise ValueError(
                    f'selection "{name}": indices must be ascending, without '
                    "duplicates"
                )

            selections[name] = Selection(indices, tuple(saved["steps"]))

        return cls(
            size, selections, content.get("pipeline"), dict(content.get("code", {}))
        )
