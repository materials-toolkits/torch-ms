"""Nodes of a pipeline: Node, their base, and Output, Branch and Keep.

See torchms.data.loader.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import sys
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, get_type_hints

import torch
import yaml
from jaxtyping import Bool
from torch.utils.data import DataLoader

from torchms.config import InvalidConfig, _build
from torchms.data.batching import Structures
from torchms.data.loader.config import LoaderConfig, detect_config, place
from torchms.data.loader.hardware import Hardware, detect_hardware
from torchms.data.loader.selections import Dataset, Selection, Selections

# structures of the batches given to the nodes, at least, when the
# configuration is detected: assign is cheap, large batches read faster
SELECT_BATCH_SIZE = 4096


@dataclass(frozen=True)
class Node(ABC):  # pylint: disable=too-many-public-methods
    """A node of a pipeline: gives a part of its selection to each child.

    A subclass is a frozen dataclass whose fields are its settings, and which
    defines assign, or evaluate for a node which reads nothing (Branch, Output).
    Its repr, without its children, says what it does and is
    saved with the selections it makes (see Selection.steps): a field which
    does not change what assign gives is declared with repr=False.

    The selection is read batch by batch, in its order, and given to assign.

    A node keeps its children in its own fields, given first to its
    constructor, and gives them by the property children: a field child for
    one child (Keep), nodes for several (Branch, Split), or each child with a
    setting of its own (Case of ByProperty). A node of your own does
    the same, with repr=False on the field, and its fields child and nodes are
    read as nodes from YAML (see from_mapping):

    ```python
    @dataclass(frozen=True)
    class Below(Node):
        nodes: tuple[Node, ...] = field(repr=False)
        limit: int

        @property
        def children(self) -> tuple[Node, ...]:
            return self.nodes

        def assign(self, structures):
            below = structures.num_atoms < self.limit
            return torch.stack([below, ~below])

    Below((Output("small"), Output("large")), limit=8)
    ```
    """

    @property
    def children(self) -> tuple[Node, ...]:
        """The nodes the parts of the selection are given to, in the order of
        the rows of assign: none by default."""
        return ()

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        """Which children the structures of a batch go to.

        Defined by every subclass which does not override evaluate.

        Args:
            structures: The structures of a batch, on the device of the
                configuration of Node.selections.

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
    ) -> dict[str, tuple[tuple[str, ...], ...]]:
        """Selections named by the node itself, with their routes: none."""
        return {}

    def routes(
        self, steps: tuple[str, ...] = ()
    ) -> dict[str, tuple[tuple[str, ...], ...]]:
        """The routes of each selection below the node, without computing it.

        A route is the steps from the first node of the pipeline to an Output:
        the ones evaluate gives it, which the cache compares. Outputs of the
        same name are one selection, the structures of all of them, with a
        route each, in the order of the pipeline.

        Args:
            steps: Steps from the root to this node.

        Returns:
            The routes from the root to each selection, by name.

        Examples:
            >>> from torchms.data.loader import Split
            >>> split = Split(Output("a"), Output("b"), Output("a"), ratios=(0.4, 0.2, 0.4))
            >>> for route in split.routes()["a"]:
            ...     print(route)
            ('Split(fractions=(0.4, 0.2, 0.4), seed=0)[0]',)
            ('Split(fractions=(0.4, 0.2, 0.4), seed=0)[2]',)
        """
        merged = self.named(steps)
        for index, child in enumerate(self.children):
            below = child.routes(self.child_steps(steps, index))
            for name, routes in below.items():
                merged[name] = merged.get(name, ()) + routes

        return merged

    def dispatch(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        device: torch.device,
        selection: Selection,
    ) -> Bool[torch.Tensor, "n_children n"]:
        """Dispatch the structures of the selection to the children, with assign.

        Args:
            dataset: The dataset given to Node.selections, where config puts it.
            config: How the dataset is read.
            device: Device of the batches given to assign.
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
        workers = config.num_workers if config.storage == "file" else 0
        if workers > 0:
            Hardware.allow_open_files()

        loader = DataLoader(
            dataset,
            batch_size=config.loader_batch_size,
            sampler=selection.indices.tolist(),
            num_workers=workers,
        )

        masks = [torch.zeros(len(self.children), 0, dtype=torch.bool)]
        for structures in loader:
            structures = structures.to(device)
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
        device: torch.device,
        selection: Selection,
    ) -> dict[str, Selection]:
        """Selections named below the node, computed recursively.

        Args:
            dataset: The dataset given to Node.selections, where config puts it.
            config: How the dataset is read.
            device: Device of the batches given to assign.
            selection: The selection given to the node.

        Returns:
            The selections named below the node, by name.
        """
        masks = self.dispatch(dataset, config, device, selection)

        # the children of the node, not its structures: a few at most
        results: dict[str, Selection] = {}
        for index, child in enumerate(self.children):
            # positions in the selection, to positions in the dataset: the
            # mask keeps the order, the indices of the child stay ascending
            local = masks[index].nonzero().squeeze(1)
            part = Selection(
                selection.indices[local], (self.child_steps(selection.steps, index),)
            )
            results = Selection.merged(
                results, child.evaluate(dataset, config, device, part)
            )

        return results

    def selections(
        self,
        dataset: Dataset,
        cache: str | os.PathLike | bool = True,
        *,
        config: LoaderConfig | None = None,
    ) -> Selections:
        """Make the selections of the pipeline which starts at this node.

        What dataset.select is built on: it gives the outputs as datasets,
        this gives their indices, see Outputs.

        The selections are kept in a JSON file of the pipeline, next to the
        file of the dataset by default (see Selections.default_file), and not
        kept for a dataset in memory unless cache is a file. When it
        has them, made by the same code (see code), they are read from it and
        the dataset is not even loaded. Otherwise they are computed, and the
        file is written.

        The batches given to the nodes are on the default device, the GPU if
        there is one.

        Args:
            dataset: The dataset to select: a published one opened by
                load_dataset, a file opened by HDF5Dataset, a dataset in
                memory or an output of another pipeline. Its transform is not
                applied to the structures given to the nodes.
            cache: The JSON file of the selections. True for the default
                file of the dataset, see Selections.default_file, False to
                compute without file.
            config: How the dataset is read, see auto_loader: where it lives,
                the size of the batches given to the nodes and the workers of
                a file. Detected by default.

        Returns:
            The selections named in the pipeline, by name: the indices of the
            structures of each one in the dataset.

        Raises:
            ValueError: If a node does not give one row per child, or if the
                file of the selections is the one of another pipeline or of a
                dataset of another size.
        """
        plain = dataset.with_transform(None)
        num_structures = len(plain)

        # the names are checked before anything is computed
        routes = self.routes()

        file: str | os.PathLike | None
        if cache is True:
            file = Selections.default_file(plain, self.digest())
        elif cache is False:
            file = None
        else:
            file = cache
        code = self.code() if file is not None else {}

        if file is not None and os.path.exists(file):
            saved = Selections.load(file, num_structures)
            if saved.routes() != routes:
                raise ValueError(
                    f"{os.fspath(file)} holds the selections of another pipeline"
                )

            # a module without file may have changed: computed again
            if saved.code == code and "unknown" not in code.values():
                # nothing to compute: the dataset is not loaded
                return saved

        hardware = detect_hardware()
        if config is None:
            config = detect_config(plain, SELECT_BATCH_SIZE, hardware)

        root = Selection(torch.arange(num_structures, dtype=torch.int64))
        placed = place(plain, config, hardware.device)
        made = self.evaluate(placed, config, hardware.device, root)

        try:
            mapping = self.to_mapping()
        except ValueError:
            # a class defined in a function: the pipeline cannot be written
            mapping = None

        selections = Selections(
            num_structures, {name: made[name] for name in routes}, mapping, code
        )
        if file is not None:
            selections.save(file)

        return selections

    def digest(self) -> str:
        """Short hash of the routes of the pipeline: its identity, in file names.

        The same pipeline has the same digest, in any process; a pipeline
        whose routes change, a node, a setting or the name of a selection, has
        another.

        Examples:
            >>> len(Output("a").digest())
            12
        """
        # a selection of one output is written by its route, as before outputs
        # of the same name were joined: the digests of those pipelines stay
        routes = {
            name: routes[0] if len(routes) == 1 else routes
            for name, routes in self.routes().items()
        }
        text = json.dumps(routes, sort_keys=True)

        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def modules(self) -> set[str]:
        """Modules of the classes of the nodes of the pipeline.

        Examples:
            >>> Branch(Output("a")).modules()
            {'torchms.data.loader.node'}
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
        """Version of the code of a module: a hash of its file, "file <hash>".

        The file is the code which runs: a change of the file changes the
        version, a commit or a change of another file does not. "unknown"
        for a module without file, a notebook or code run from stdin: its
        selections are computed again at each call, see selections.

        Args:
            module: Name of a module, imported.

        Examples:
            >>> Node.version("torchms.data.loader.node").startswith("file ")
            True
        """
        file = getattr(sys.modules.get(module), "__file__", None)
        if file is None or not os.path.isfile(file):
            return "unknown"

        with open(file, "rb") as source:
            return f"file {hashlib.sha256(source.read()).hexdigest()[:12]}"

    @classmethod
    def import_path(cls) -> str:
        """The path of the class, which a pipeline is saved with, see path_of.

        Examples:
            >>> Branch.import_path()
            'torchms.data.loader.node.Branch'
        """
        return Node.path_of(cls)

    @staticmethod
    def path_of(kind: type) -> str:
        """The import path of a class: of a node, or of the condition of a Keep.

        Raises:
            ValueError: If the class is defined in a function: it cannot be
                imported back.
        """
        if "<locals>" in kind.__qualname__:
            raise ValueError(
                f"{kind.__qualname__} is defined in a function: a pipeline with "
                "it cannot be saved, define it in a module"
            )

        return f"{kind.__module__}.{kind.__qualname__}"

    @staticmethod
    def changed(instance: Any) -> dict[str, Any]:
        """The settings of a dataclass which differ from their defaults.

        Examples:
            >>> from torchms.data import Filter
            >>> Node.changed(Filter(max_atoms=64))
            {'max_atoms': 64}
        """
        settings = {}
        for setting in dataclasses.fields(instance):
            if not (setting.init and setting.repr):
                continue

            value = getattr(instance, setting.name)
            if setting.default is not dataclasses.MISSING:
                default = setting.default
            elif setting.default_factory is not dataclasses.MISSING:
                default = setting.default_factory()
            else:
                settings[setting.name] = value
                continue

            if value != default:
                settings[setting.name] = value

        return settings

    @staticmethod
    def plain(value: Any) -> Any:
        """A setting of a node as YAML writes it: tuples become lists.

        A node or a Case is written by its to_mapping. Another
        dataclass, the condition of a Keep, is written as the import path of
        its class with the settings which differ from their defaults.

        Examples:
            >>> Node.plain({"elements": (1, 6), "limits": [(0, 1)]})
            {'elements': [1, 6], 'limits': [[0, 1]]}
            >>> from torchms.data import Filter
            >>> Node.plain(Filter(elements=(1, 6)))
            {'torchms.data.filters.Filter': {'elements': [1, 6]}}
        """
        written = getattr(value, "to_mapping", None)
        if callable(written) and not isinstance(value, type):
            return written()

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                Node.path_of(type(value)): {
                    name: Node.plain(item) for name, item in Node.changed(value).items()
                }
            }

        if isinstance(value, (tuple, list)):
            return [Node.plain(item) for item in value]

        if isinstance(value, Mapping):
            return {name: Node.plain(item) for name, item in value.items()}

        return value

    def to_mapping(self) -> str | dict[str, Any]:
        """The pipeline which starts at the node, as YAML writes it.

        The settings of the node, then its children.

        Examples:
            >>> Branch(Output("a"), Output("b")).to_mapping()
            {'torchms.data.loader.node.Branch': {'nodes': ['a', 'b']}}
        """
        settings: dict[str, Any] = {}
        children: dict[str, Any] = {}
        for setting in dataclasses.fields(self):
            if setting.init:
                value = getattr(self, setting.name)
                kept = children if Node.holds_nodes(value) else settings
                kept[setting.name] = Node.plain(value)

        return {self.import_path(): {**settings, **children}}

    @staticmethod
    def holds_nodes(value: Any) -> bool:
        """Whether a field holds children: a node or a Case, or a tuple of
        them.

        Examples:
            >>> Node.holds_nodes((Output("a"), Output("b"))), Node.holds_nodes(0.5)
            (True, False)
        """
        if isinstance(value, Node) or isinstance(getattr(value, "node", None), Node):
            return True

        return (
            isinstance(value, tuple)
            and len(value) > 0
            and all(Node.holds_nodes(item) for item in value)
        )

    @staticmethod
    def imported(path: str, where: str, base: type | None = None) -> type:
        """A class from its import path: of a node, or of a condition of Keep.

        Args:
            path: Import path of the class, "module.Class".
            where: Where the class is in the pipeline, for the errors.
            base: The class it must be a subclass of: Node for a node, None
                for a condition (see Keep).

        Raises:
            InvalidConfig: If there is no such class, or if it is not a
                subclass of base.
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

        if not isinstance(found, type):
            raise InvalidConfig(f'"{where}": {path} is not a class')

        if base is not None and not issubclass(found, base):
            raise InvalidConfig(f'"{where}": {path} is not a {base.__name__}')

        return found

    @staticmethod
    def checked_nodes(nodes: tuple[Any, ...], owner: str) -> tuple[Node, ...]:
        """The children given to a node, checked: nodes, at least one.

        Raises:
            TypeError: If a child is not a node.
            ValueError: If there is none.
        """
        if len(nodes) == 0:
            raise ValueError(f"{owner} must have children")

        for child in nodes:
            if not isinstance(child, Node):
                raise TypeError(f"the children of {owner} are nodes, not {child!r}")

        return tuple(nodes)

    @staticmethod
    def listed(value: Any, where: str) -> list[Any]:
        """A list read from YAML: the children of a node.

        Raises:
            InvalidConfig: If the value is not a list.
        """
        if not isinstance(value, list):
            raise InvalidConfig(f'"{where}" must be a list')

        return value

    @classmethod
    def read_settings(cls, settings: Mapping[str, Any], where: str) -> dict[str, Any]:
        """The fields of a node from what YAML reads, by their names.

        The fields child and nodes are read as nodes, see from_mapping, the
        others by their types: an integer for a float is a float, a list for
        a tuple a tuple.

        Args:
            settings: The fields read.
            where: Where the node is in the pipeline, for the errors.

        Raises:
            InvalidConfig: If a field is not one of the class, or of the wrong
                type.
        """
        fields = {setting.name for setting in dataclasses.fields(cls) if setting.init}
        unknown = sorted(set(settings) - fields)
        if len(unknown) > 0:
            raise InvalidConfig(f'unknown fields {unknown} in "{where}"')

        hints = get_type_hints(cls)
        read: dict[str, Any] = {}
        for name, given in settings.items():
            if name == "child":
                read[name] = Node.from_mapping(given, f"{where}.child")
            elif name == "nodes":
                read[name] = tuple(
                    Node.from_mapping(item, f"{where}.nodes[{index}]")
                    for index, item in enumerate(Node.listed(given, f"{where}.nodes"))
                )
            else:
                read[name] = _build(hints[name], given, f"{where}.{name}")

        return read

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        """The node from its fields, as YAML reads them, see read_settings.

        A node whose constructor does not take its fields by their names
        overrides it, Branch for its nodes.

        Raises:
            InvalidConfig: If a field is missing, unknown, or of the wrong type.
        """
        read = cls.read_settings(settings, where)

        missing = sorted(
            setting.name
            for setting in dataclasses.fields(cls)
            if setting.init
            and setting.name not in read
            and setting.default is dataclasses.MISSING
            and setting.default_factory is dataclasses.MISSING
        )
        if len(missing) > 0:
            raise InvalidConfig(f'missing fields {missing} in "{where}"')

        return cls(**read)

    @staticmethod
    def from_mapping(value: Any, where: str = "pipeline") -> Node:
        """A pipeline from what YAML reads, see to_mapping.

        Args:
            value: The name of an output, or a mapping from the import path of
                the class of a node to its fields: its settings and its
                children.
            where: Where the node is in the pipeline, for the errors.

        Raises:
            InvalidConfig: If a node is not written as one class and its
                fields, if a class is not a Node, or if its fields are not the
                ones of the class.

        Examples:
            >>> mapping = {"torchms.data.loader.Branch": {"nodes": ["a"]}}
            >>> Node.from_mapping(mapping)
            Branch()
            >>> Node.from_mapping(mapping).children
            (Output(name='a'),)
        """
        if isinstance(value, str):
            return Output(value)

        if not isinstance(value, Mapping) or len(value) != 1:
            raise InvalidConfig(
                f'"{where}" must be the name of an output, or one class of node '
                "with its fields"
            )

        ((path, settings),) = value.items()
        cls = Node.imported(path, where, Node)

        settings = {} if settings is None else settings
        if not isinstance(settings, Mapping):
            raise InvalidConfig(f'"{where}": the fields of {path} must be a mapping')

        try:
            return cls.from_settings(settings, where)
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
class Output(Node):
    """An output of the pipeline: names the selection given to it.

    dataset.select(pipeline) gives the dataset of the selection by this name,
    outputs["train"], see Outputs. An output has no child.

    Examples:
        >>> Output("train").routes()
        {'train': ((),)}
    """

    name: str

    def __post_init__(self):
        if len(self.name) == 0:
            raise ValueError("a selection must have a name")

    def named(self, steps: tuple[str, ...]) -> dict[str, tuple[tuple[str, ...], ...]]:
        return {self.name: (steps,)}

    def to_mapping(self) -> str | dict[str, Any]:
        return self.name

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        device: torch.device,
        selection: Selection,
    ) -> dict[str, Selection]:
        return {self.name: selection}


@dataclass(frozen=True, init=False)
class Branch(Node):
    """Give the whole selection to every child, without reading it.

    A selection which is named and cut again is a branch of an output and of the
    node which cuts it.

    The selection is given as it is: a branch computes nothing, and is not
    one of the steps of the selections below it. Adding a child to a branch,
    or changing their order, does not change the selections of the others.

    Attributes:
        nodes: The children, given as they are: Branch(Output("a"), Output("b")).

    Examples:
        >>> Branch(Output("a"), Output("b")).routes(("x",))
        {'a': (('x',),), 'b': (('x',),)}
    """

    nodes: tuple[Node, ...] = field(repr=False)

    def __init__(self, *nodes: Node):
        object.__setattr__(self, "nodes", Node.checked_nodes(nodes, "Branch"))

    @property
    def children(self) -> tuple[Node, ...]:
        return self.nodes

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        read = cls.read_settings(settings, where)
        return cls(*read.get("nodes", ()))

    def child_steps(self, steps: tuple[str, ...], child: int) -> tuple[str, ...]:
        return steps

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        device: torch.device,
        selection: Selection,
    ) -> dict[str, Selection]:
        results: dict[str, Selection] = {}
        for index, child in enumerate(self.children):
            # the same indices, not copied
            part = Selection(
                selection.indices, (self.child_steps(selection.steps, index),)
            )
            results = Selection.merged(
                results, child.evaluate(dataset, config, device, part)
            )

        return results


@dataclass(frozen=True)
class Keep(Node):
    """Keep the structures which pass a condition: one child.

    The condition is a frozen dataclass called on the structures of a batch,
    which gives the mask of the structures kept: Filter of torchms.data, or
    one of your own (see torchms.data.filters). A dataclass, so that it says
    what it does: its repr names the selections and their file, see
    Node.routes, and it is written to YAML with its settings.

    Attributes:
        child: The node the structures kept are given to.
        condition: The condition, called on the structures of a batch.

    Examples:
        >>> from torchms.data import Filter
        >>> node = Keep(Output("small"), Filter(max_atoms=4))
        >>> node
        Keep(Filter(max_atoms=4))
        >>> structures = Structures.collate([Structures.diamond(), Structures.water()])
        >>> node.assign(structures)
        tensor([[False,  True]])
    """

    child: Node = field(repr=False)
    condition: Any

    def __post_init__(self):
        if not isinstance(self.child, Node):
            raise TypeError(
                f"the child of Keep is a node, not {self.child!r}: "
                "Keep(child, condition)"
            )

        condition = self.condition
        if not (
            dataclasses.is_dataclass(condition)
            and not isinstance(condition, type)
            and type(condition).__dataclass_params__.frozen  # type: ignore
            and callable(condition)
        ):
            raise TypeError(
                "the condition of Keep must be a frozen dataclass called on the "
                f"structures, not {condition!r}: write one with "
                "@dataclass(frozen=True) and __call__(self, structures), see "
                "torchms.data.filters"
            )

    def __repr__(self) -> str:
        return f"Keep({Keep.describe(self.condition)})"

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.child,)

    @staticmethod
    def describe(condition: Any) -> str:
        """The condition, with the settings which differ from their defaults.

        Examples:
            >>> from torchms.data import Filter
            >>> Keep.describe(Filter(max_atoms=64, periodic=True))
            'Filter(max_atoms=64, periodic=True)'
        """
        settings = ", ".join(
            f"{name}={value!r}" for name, value in Node.changed(condition).items()
        )

        return f"{type(condition).__qualname__}({settings})"

    def assign(self, structures: Structures) -> Bool[torch.Tensor, "1 n_struct"]:
        return self.condition(structures).unsqueeze(0)

    def modules(self) -> set[str]:
        """Modules of the nodes and of the condition: its code is tracked too.

        Examples:
            >>> from torchms.data import Filter
            >>> sorted(Keep(Output("a"), Filter()).modules())
            ['torchms.data.filters', 'torchms.data.loader.node']
        """
        return super().modules() | {type(self.condition).__module__}

    @classmethod
    def read_settings(cls, settings: Mapping[str, Any], where: str) -> dict[str, Any]:
        """The child, and the condition built from its class and its settings,
        see Node.plain.

        Raises:
            InvalidConfig: If the condition is not one class with its settings,
                or if its settings are not the fields of the class.
        """
        written = settings.get("condition")
        location = f"{where}.condition"
        if not isinstance(written, Mapping) or len(written) != 1:
            raise InvalidConfig(
                f'"{location}" must be one class of condition with its settings'
            )

        ((path, given),) = written.items()
        condition = Node.imported(path, location)
        if not dataclasses.is_dataclass(condition):
            raise InvalidConfig(f'"{location}": {path} is not a dataclass')

        try:
            built = _build(condition, dict(given or {}), location)
        except (TypeError, ValueError) as error:
            raise InvalidConfig(f'"{location}": {error}') from error

        others = {
            name: value for name, value in settings.items() if name != "condition"
        }
        return {**super().read_settings(others, where), "condition": built}
