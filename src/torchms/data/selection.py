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
* Leaf: no child, names the selection given to it, which Node.select returns.

A new behaviour is a subclass of Node or of Filter, with its own assign.

```python
pipeline = SomeFilter(children=(
    Branch(children=(
        Leaf("filtered"),
        SomeSplit(children=(Leaf("train"), Leaf("val"), Leaf("test"))),
    )),
))

# kept in mp-20.selections.json, next to mp-20.hdf5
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

The selections are kept in a JSON file, all of them in the same one, next to
the file of the dataset by default. Each one is saved with its steps, the
nodes which made it (see Node.routes): a selection is computed again only
when its steps changed.
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import torch
from jaxtyping import Bool, Int
from torch.utils.data import DataLoader

from torchms.data.auto import LoaderConfig, detect_config, detect_hardware, place
from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.memory import InMemoryDataset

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
        cached: Mapping[str, Selection],
    ) -> dict[str, Selection]:
        """Selections named below the node, computed recursively.

        Args:
            dataset: The dataset given to Node.select, where config puts it.
            config: How the dataset is read.
            selection: The selection given to the node.
            cached: Selections already computed, by name. The ones made by the
                same steps are taken instead of being computed again.

        Returns:
            The selections named below the node, by name.
        """
        below = self.routes(selection.steps)
        if all(
            name in cached and cached[name].steps == steps
            for name, steps in below.items()
        ):
            return {name: cached[name] for name in below}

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
            results.update(child.evaluate(dataset, config, part, cached))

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

        The selections are kept in a JSON file, next to the file of the
        dataset by default (see Selections.default_file). The ones it has, made by the
        same steps, are taken from it instead of being computed again: a node
        whose selections are all there reads nothing, and the dataset is not
        even loaded when they all are. The ones computed are added to it, the
        others it has are kept.

        Args:
            dataset: The dataset given to the node. Its transform is not
                applied to the structures given to the nodes.
            cache: The JSON file of the selections. True for the one next to
                the file of the dataset, False to compute without file.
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
                the one of a dataset of another size.
        """
        plain = dataset.with_transform(None)
        num_structures = len(plain)

        # the names are checked before anything is computed
        routes = self.routes()

        file = Selections.default_file(plain) if cache is True else cache
        saved = Selections(num_structures, {})
        if file is not False and os.path.exists(file):
            saved = Selections.load(file, num_structures)

        if all(
            name in saved and saved.selections[name].steps == steps
            for name, steps in routes.items()
        ):
            # nothing to compute: the dataset is not loaded
            return Selections(
                num_structures, {name: saved.selections[name] for name in routes}
            )

        if config is None:
            config = detect_config(plain, batch_size, detect_hardware(device))

        root = Selection(torch.arange(num_structures, dtype=torch.int64))
        made = self.evaluate(place(plain, config), config, root, saved.selections)
        selections = Selections(num_structures, {name: made[name] for name in routes})

        if file is not False:
            (saved | selections).save(file)

        return selections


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

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        selection: Selection,
        cached: Mapping[str, Selection],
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
        cached: Mapping[str, Selection],
    ) -> dict[str, Selection]:
        results: dict[str, Selection] = {}
        for index, child in enumerate(self.children):
            # the same indices, not copied
            part = Selection(
                selection.indices, self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, part, cached))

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
        FORMAT: What a file of selections says it is.
        VERSION: Version of the layout of the file.
    """

    num_structures: int
    selections: dict[str, Selection]

    FORMAT: ClassVar[str] = "torchms-selections"
    VERSION: ClassVar[int] = 1

    def __getitem__(self, name: str) -> Int[torch.Tensor, "n"]:
        """Indices of the structures of a selection, in the dataset."""
        return self.selections[name].indices

    def __contains__(self, name: str) -> bool:
        return name in self.selections

    def names(self) -> list[str]:
        """Names of the selections."""
        return list(self.selections)

    @staticmethod
    def default_file(dataset: Dataset) -> str:
        """The file of the selections of a dataset, next to its own file.

        Examples:
            >>> import tempfile
            >>> from torchms.data.batching import Structures
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     file = os.path.join(directory, "mp-20.hdf5")
            ...     HDF5Dataset.from_structures(file, Structures.diamond())
            ...     os.path.basename(Selections.default_file(HDF5Dataset(file)))
            'mp-20.selections.json'

        Raises:
            ValueError: If the dataset has no file of its own: it is in
                memory, or it is some of the structures of its file.
        """
        if not isinstance(dataset, HDF5Dataset) or dataset.indices is not None:
            raise ValueError(
                "the selections of a dataset in memory, or of a subset of a "
                "file, have no file by default: give cache a file, or False"
            )

        return os.path.splitext(dataset.hdf5_file)[0] + ".selections.json"

    def __or__(self, other: Selections) -> Selections:
        """The selections of both, the ones of other replacing the same names.

        Raises:
            ValueError: If they are the selections of datasets of different
                sizes.

        Examples:
            >>> a = Selections(4, {"x": Selection(torch.tensor([0])),
            ...                    "y": Selection(torch.tensor([1]))})
            >>> b = Selections(4, {"y": Selection(torch.tensor([2, 3]))})
            >>> merged = a | b
            >>> merged.names(), merged["y"]
            (['x', 'y'], tensor([2, 3]))
        """
        if other.num_structures != self.num_structures:
            raise ValueError(
                f"selections of datasets of {self.num_structures} and "
                f"{other.num_structures} structures cannot be merged"
            )

        return Selections(self.num_structures, {**self.selections, **other.selections})

    def save(self, file: str | os.PathLike) -> None:
        """Write the selections to a JSON file, replacing it.

        The file is written next to it then moved: it is never left half
        written.
        """
        content = {
            "format": self.FORMAT,
            "version": self.VERSION,
            "num_structures": self.num_structures,
            "selections": {
                name: {
                    "steps": list(selection.steps),
                    "indices": selection.indices.tolist(),
                }
                for name, selection in self.selections.items()
            },
        }

        temporary = f"{os.fspath(file)}.tmp"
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

        return cls(size, selections)
