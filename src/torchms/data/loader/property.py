"""Nodes which read a property of the structures: ByProperty, and the published files.

StandardSplit gives back the published split of a benchmark, Unique the
structures without their duplicates, CoreMofVariant a variant of CoRE MOF.
See torchms.data.loader.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch
from jaxtyping import Bool

from torchms.config import InvalidConfig, _build
from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.loader.config import LoaderConfig
from torchms.data.loader.node import Node
from torchms.data.loader.selections import Dataset, Selection


@dataclass(frozen=True)
class Case:
    """A child of a ByProperty or a BySource, with the value it is given.

    Attributes:
        node: The child.
        value: The value of the property of the structures given to it, for
            ByProperty, or the name of their source, for BySource.

    Examples:
        >>> from torchms.data.loader import Output
        >>> Case(Output("molecules"), 1).to_mapping()
        {'node': 'molecules', 'value': 1.0}
        >>> Case(Output("crystals"), "mp-20").to_mapping()
        {'node': 'crystals', 'value': 'mp-20'}
    """

    node: Node
    value: float | str

    def __post_init__(self):
        if not isinstance(self.node, Node):
            raise TypeError(f"the node of a case is a node, not {self.node!r}")

        if not isinstance(self.value, str):
            object.__setattr__(self, "value", float(self.value))

    def to_mapping(self) -> dict[str, Any]:
        """The case as YAML writes it: its node and its value."""
        return {"node": self.node.to_mapping(), "value": self.value}

    @staticmethod
    def from_mapping(value: Any, where: str) -> Case:
        """A case from what YAML reads, see to_mapping.

        Raises:
            InvalidConfig: If the value is not a node and a value.
        """
        if not isinstance(value, Mapping) or set(value) != {"node", "value"}:
            raise InvalidConfig(f'"{where}" must be a node and a value')

        given = value["value"]
        return Case(
            Node.from_mapping(value["node"], f"{where}.node"),
            given if isinstance(given, str) else _build(float, given, f"{where}.value"),
        )


@dataclass(frozen=True, init=False)
class ByProperty(Node):
    """Give each structure to the child of the value of one of its properties.

    Each child is given with its value, as a Case:
    ByProperty("source", Case(Output("crystals"), 0), Case(Output("molecules"), 1)).

    Every structure must have the value of a child: a structure of another
    value, or without one (NaN), raises an error instead of being dropped. A
    Keep before the node drops structures on purpose.

    Attributes:
        name: Name of the property, in Structures.properties.
        cases: The children with their values, in their order.

    Examples:
        >>> from torchms.data.loader import Output
        >>> node = ByProperty(
        ...     "source", Case(Output("crystals"), 0), Case(Output("molecules"), 1)
        ... )
        >>> node
        ByProperty(name='source', values=(0.0, 1.0))
        >>> structures = Structures.collate(
        ...     [Structures.diamond(), Structures.water(), Structures.diamond()]
        ... )
        >>> structures.properties["source"] = torch.tensor([0.0, 1.0, 0.0])
        >>> node.assign(structures)
        tensor([[ True, False,  True],
                [False,  True, False]])
    """

    name: str
    cases: tuple[Case, ...] = field(repr=False)

    def __init__(self, name: str, *cases: Case):
        if len(cases) == 0:
            raise ValueError(f'ByProperty("{name}") must have cases')

        for case in cases:
            if not isinstance(case, Case):
                raise TypeError(
                    "the children of ByProperty are given with their values, "
                    f"Case(node, value), not {case!r}"
                )
            if isinstance(case.value, str):
                raise TypeError(
                    f'the value of a case of ByProperty is a number, not "{case.value}": '
                    "the source of the structures is read by BySource"
                )

        object.__setattr__(self, "name", name)
        object.__setattr__(self, "cases", tuple(cases))

    def __repr__(self) -> str:
        # the key of the parts in the files of selections: kept as it is
        return f"ByProperty(name={self.name!r}, values={self.values!r})"

    @property
    def values(self) -> tuple[float, ...]:
        """The value of each child, in their order."""
        return tuple(float(case.value) for case in self.cases)

    @property
    def children(self) -> tuple[Node, ...]:
        return tuple(case.node for case in self.cases)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        others = {name: value for name, value in settings.items() if name != "cases"}
        written = Node.listed(settings.get("cases"), f"{where}.cases")
        cases = [
            Case.from_mapping(item, f"{where}.cases[{index}]")
            for index, item in enumerate(written)
        ]
        if "name" not in others:
            raise InvalidConfig(f"missing fields ['name'] in \"{where}\"")

        return cls(cls.read_settings(others, where)["name"], *cases)

    @staticmethod
    def read(structures: Structures, name: str, node: Node) -> torch.Tensor:
        """The values of a property of the structures, which a node reads.

        Raises:
            ValueError: If the structures do not have the property.
        """
        if name not in structures.properties:
            raise ValueError(
                f'the structures have no property "{name}", which {node!r} '
                f"reads: {sorted(structures.properties)}"
            )

        return structures.properties[name]

    @staticmethod
    def masks(
        given: torch.Tensor, values: torch.Tensor, name: str, node: Node
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        """Which child of a value each structure goes to.

        Args:
            given: The values of the property of the structures.
            values: The value of each child.
            name: Name of the property, for the errors.
            node: The node, for the errors.

        Raises:
            ValueError: If a structure has the value of no child.
        """
        masks = values.to(given.dtype)[:, None] == given[None, :]

        lost = int((~masks.any(dim=0)).sum())
        if lost > 0:
            raise ValueError(
                f"{lost} of the {len(given)} structures of a batch have a value "
                f'of "{name}" without a child of {node!r}: give a child to '
                f"each value, or filter them before"
            )

        return masks

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        given = ByProperty.read(structures, self.name, self)
        values = torch.tensor(self.values, device=given.device)

        return ByProperty.masks(given, values, self.name, self)


@dataclass(frozen=True, init=False)
class BySource(Node):
    """Give each structure to the child of the dataset it comes from.

    For a pipeline on several datasets, load_dataset(["lematerial", "mp-20"],
    select=pipeline): each child is given with the name of its dataset, as a
    Case, BySource(Case(Output("crystals"), "mp-20"), Case(Output("molecules"),
    "qm9")). The names are the sources of the dataset selected, the names
    given to load_dataset (see HDF5Dataset.concat).

    The structures are not read: where each one comes from is known from the
    dataset. Every structure must have the dataset of a child, as for
    ByProperty: a Keep before the node drops structures on purpose, or give the
    datasets you do not cut the same Output.

    Attributes:
        cases: The children with the names of their datasets, in their order.

    Examples:
        >>> from torchms.data.loader import Output
        >>> from torchms.data.memory import InMemoryDataset
        >>> node = BySource(Case(Output("c"), "crystals"), Case(Output("m"), "molecules"))
        >>> node
        BySource(names=('crystals', 'molecules'))
        >>> crystals = InMemoryDataset(Structures.collate([Structures.diamond()] * 2))
        >>> molecules = InMemoryDataset(Structures.collate([Structures.water()] * 3))
        >>> both = InMemoryDataset.concat([crystals, molecules], ["crystals", "molecules"])
        >>> selections = node.selections(both, cache=False)
        >>> selections["c"], selections["m"]
        (tensor([0, 1]), tensor([2, 3, 4]))
    """

    cases: tuple[Case, ...] = field(repr=False)

    def __init__(self, *cases: Case):
        if len(cases) == 0:
            raise ValueError("BySource must have cases")

        for case in cases:
            if not isinstance(case, Case) or not isinstance(case.value, str):
                raise TypeError(
                    "the children of BySource are given with the names of their "
                    f'datasets, Case(node, "name"), not {case!r}'
                )

        names = [case.value for case in cases]
        if len(set(names)) != len(names):
            raise ValueError(f"BySource has a dataset given twice: {names}")

        object.__setattr__(self, "cases", tuple(cases))

    def __repr__(self) -> str:
        # the key of the parts in the files of selections
        return f"BySource(names={self.names!r})"

    @property
    def names(self) -> tuple[str, ...]:
        """The name of the dataset of each child, in their order."""
        return tuple(str(case.value) for case in self.cases)

    @property
    def children(self) -> tuple[Node, ...]:
        return tuple(case.node for case in self.cases)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        unknown = sorted(set(settings) - {"cases"})
        if unknown:
            raise InvalidConfig(f'unknown fields {unknown} in "{where}"')

        written = Node.listed(settings.get("cases"), f"{where}.cases")
        return cls(
            *(
                Case.from_mapping(item, f"{where}.cases[{index}]")
                for index, item in enumerate(written)
            )
        )

    @staticmethod
    def sources_of(dataset: Dataset, indices: torch.Tensor) -> torch.Tensor:
        """The source of some structures of a dataset, without reading them.

        Args:
            dataset: A dataset from files or in memory.
            indices: Positions of the structures in the dataset, on the CPU.

        Returns:
            The position of the source of each one in dataset.sources, on the CPU.
        """
        if isinstance(dataset, HDF5Dataset):
            rows = dataset.rows(indices.numpy())
            files = np.searchsorted(dataset.file_ptr, rows, side="right") - 1
            return torch.from_numpy(files).long()

        return dataset.structures.source[indices.to(dataset.device())].cpu()

    def dispatch(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        device: torch.device,
        selection: Selection,
    ) -> Bool[torch.Tensor, "n_children n"]:
        # where each structure comes from is known without reading it
        sources = list(dataset.sources)
        unknown = [name for name in self.names if name not in sources]
        if unknown:
            raise ValueError(
                f"{self!r}: the dataset has no source {unknown}, its sources are "
                f"{sources}"
            )

        positions = torch.tensor([sources.index(name) for name in self.names])
        given = BySource.sources_of(dataset, selection.indices)
        masks = positions[:, None] == given[None, :]

        lost = (~masks.any(dim=0)).nonzero().squeeze(1)
        if len(lost) > 0:
            missing = sorted({sources[int(source)] for source in given[lost]})
            raise ValueError(
                f"{len(lost)} structures come from {missing}, without a child of "
                f"{self!r}: give a case to each dataset, or filter them before"
            )

        return masks


@dataclass(frozen=True, init=False)
class StandardSplit(Node):
    """Give back the published split of a dataset: train, val and test of mp-20.

    The structures of a dataset published in parts have the property "split",
    the position of their part (0 for train, 1 for val, 2 for test). A child
    per part, in their order: two for alex-mp-20, which has no test set.

    ```python
    pipeline = StandardSplit(Output("train"), Output("val"), Output("test"))
    train = load_dataset("mp-20", select=pipeline)["train"]
    ```

    Attributes:
        nodes: The children, one per part in their order.

    Examples:
        >>> from torchms.data.loader import Output
        >>> StandardSplit(Output("train"), Output("test")).routes()["test"]
        (("StandardSplit(name='split', values=None)[1]",),)
    """

    nodes: tuple[Node, ...] = field(repr=False)

    def __init__(self, *nodes: Node):
        object.__setattr__(self, "nodes", Node.checked_nodes(nodes, "StandardSplit"))

    def __repr__(self) -> str:
        # the key of the parts in the files of selections: kept as it is
        return "StandardSplit(name='split', values=None)"

    @property
    def children(self) -> tuple[Node, ...]:
        return self.nodes

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        read = cls.read_settings(settings, where)
        return cls(*read.get("nodes", ()))

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        given = ByProperty.read(structures, "split", self)
        parts = torch.arange(len(self.nodes), device=given.device)

        return ByProperty.masks(given, parts, "split", self)


@dataclass(frozen=True)
class Unique(Node):
    """Keep one structure per group of duplicates: the unique file of a dataset.

    The structures of lematerial and oqmd have the property "unique", 1 for
    the structure kept among its duplicates, 0 for the others: the one of
    lowest energy per atom among the structures with the same fingerprint
    (lematerial), among the entries marked as duplicates by OQMD (oqmd). One
    child.

    ```python
    pipeline = Unique(Output("unique"))
    unique = load_dataset("lematerial", select=pipeline)["unique"]
    ```

    Attributes:
        child: The node the unique structures are given to.

    Examples:
        >>> from torchms.data.loader import Output
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["unique"] = torch.tensor([1.0, 0.0, 1.0])
        >>> Unique(Output("unique")).assign(structures)
        tensor([[ True, False,  True]])
    """

    child: Node = field(repr=False)

    def __post_init__(self):
        if not isinstance(self.child, Node):
            raise TypeError(f"the child of Unique is a node, not {self.child!r}")

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.child,)

    def assign(self, structures: Structures) -> Bool[torch.Tensor, "1 n_struct"]:
        return (ByProperty.read(structures, "unique", self) == 1).unsqueeze(0)


@dataclass(frozen=True)
class CoreMofVariant(Node):
    """Keep the structures of a variant of CoRE MOF: asr, fsr, ion or ncr.

    The structures of core-mof and core-mof-2024 have the property "variant",
    the position of their variant in VARIANTS: all solvent removed (asr), free
    solvent removed (fsr), and for core-mof-2024 their ions (ion) and the
    structures which are not computation-ready (ncr). The same MOF is in
    several variants: keep one, or several in a Branch. One child.

    ```python
    pipeline = CoreMofVariant(Output("fsr"), "fsr")
    fsr = load_dataset("core-mof", select=pipeline)["fsr"]
    ```

    Attributes:
        child: The node the structures of the variant are given to.
        variant: Name of the variant kept.
        VARIANTS: The variants, in the order of the values of the property.

    Examples:
        >>> from torchms.data.loader import Output
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["variant"] = torch.tensor([0.0, 1.0, 1.0])
        >>> CoreMofVariant(Output("fsr"), "fsr").assign(structures)
        tensor([[False,  True,  True]])
    """

    child: Node = field(repr=False)
    variant: str

    VARIANTS: ClassVar[tuple[str, ...]] = ("asr", "fsr", "ion", "ncr")

    def __post_init__(self):
        if not isinstance(self.child, Node):
            raise TypeError(
                f"the child of CoreMofVariant is a node, not {self.child!r}: "
                "CoreMofVariant(child, variant)"
            )

        if self.variant not in self.VARIANTS:
            raise ValueError(
                f'unknown variant "{self.variant}", must be one of '
                f"{list(self.VARIANTS)}"
            )

    @property
    def children(self) -> tuple[Node, ...]:
        return (self.child,)

    def assign(self, structures: Structures) -> Bool[torch.Tensor, "1 n_struct"]:
        variant = ByProperty.read(structures, "variant", self)

        return (variant == self.VARIANTS.index(self.variant)).unsqueeze(0)
