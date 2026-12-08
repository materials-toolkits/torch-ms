"""Nodes which read a property of the structures: ByProperty, and the published files.

StandardSplit gives back the published split of a benchmark, Unique the
structures without their duplicates, CoreMofVariant a variant of CoRE MOF.
See torchms.data.loader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from jaxtyping import Bool

from torchms.data.batching import Structures
from torchms.data.loader.node import Node


@dataclass(frozen=True)
class ByProperty(Node):
    """Give each structure to the child of the value of one of its properties.

    Every structure must have the value of a child: a structure of another
    value, or without one (NaN), raises an error instead of being dropped. A
    Keep before the node drops structures on purpose.

    Attributes:
        name: Name of the property, in Structures.properties.
        values: The value of each child, in their order. None for 0, 1, 2...
            one per child.

    Examples:
        >>> from torchms.data.loader import Leaf
        >>> node = ByProperty("source", children=(Leaf("crystals"), Leaf("molecules")))
        >>> structures = Structures.collate(
        ...     [Structures.diamond(), Structures.water(), Structures.diamond()]
        ... )
        >>> structures.properties["source"] = torch.tensor([0.0, 1.0, 0.0])
        >>> node.assign(structures)
        tensor([[ True, False,  True],
                [False,  True, False]])
    """

    name: str
    values: tuple[float, ...] | None = None

    def __post_init__(self):
        # a node is built without its children when it is loaded, see
        # Node.from_mapping, and given them after
        if (
            self.children
            and self.values is not None
            and len(self.values) != len(self.children)
        ):
            raise ValueError(
                f"{self!r} has {len(self.values)} values: it must have "
                f"{len(self.values)} children, not {len(self.children)}"
            )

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

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        given = ByProperty.read(structures, self.name, self)
        if self.values is None:
            values = torch.arange(len(self.children), device=given.device)
        else:
            values = torch.tensor(self.values, device=given.device)

        masks = values.to(given.dtype)[:, None] == given[None, :]

        lost = int((~masks.any(dim=0)).sum())
        if lost > 0:
            raise ValueError(
                f"{lost} of the {len(given)} structures of a batch have a value "
                f'of "{self.name}" without a child of {self!r}: give a child to '
                f"each value, or filter them before"
            )

        return masks


@dataclass(frozen=True)
class StandardSplit(ByProperty):
    """Give back the published split of a dataset: train, val and test of mp-20.

    The structures of a dataset published in parts have the property "split",
    the position of their part (0 for train, 1 for val, 2 for test). A child
    per part, in their order: two for alex-mp-20, which has no test set.

    ```python
    pipeline = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
    dataset = load_dataset("mp-20")
    train = dataset.subset(pipeline.select(dataset)["train"])
    ```

    Attributes:
        name: Name of the property, "split".
        values: None, the parts in their order.

    Examples:
        >>> from torchms.data.loader import Leaf
        >>> StandardSplit(children=(Leaf("train"), Leaf("test"))).routes()["test"]
        ("StandardSplit(name='split', values=None)[1]",)
    """

    name: str = "split"


@dataclass(frozen=True)
class Unique(Node):
    """Keep one structure per group of duplicates: the unique file of a dataset.

    The structures of lematerial and oqmd have the property "unique", 1 for
    the structure kept among its duplicates, 0 for the others: the one of
    lowest energy per atom among the structures with the same fingerprint
    (lematerial), among the entries marked as duplicates by OQMD (oqmd). One
    child.

    ```python
    pipeline = Unique(children=(Leaf("unique"),))
    dataset = load_dataset("lematerial")
    unique = dataset.subset(pipeline.select(dataset)["unique"])
    ```

    Examples:
        >>> from torchms.data.loader import Leaf
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["unique"] = torch.tensor([1.0, 0.0, 1.0])
        >>> Unique(children=(Leaf("unique"),)).assign(structures)
        tensor([[ True, False,  True]])
    """

    def __post_init__(self):
        if len(self.children) > 1:
            raise ValueError(f"{self!r} has one child, not {len(self.children)}")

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
    pipeline = CoreMofVariant("fsr", children=(Leaf("fsr"),))
    dataset = load_dataset("core-mof")
    fsr = dataset.subset(pipeline.select(dataset)["fsr"])
    ```

    Attributes:
        variant: Name of the variant kept.
        VARIANTS: The variants, in the order of the values of the property.

    Examples:
        >>> from torchms.data.loader import Leaf
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["variant"] = torch.tensor([0.0, 1.0, 1.0])
        >>> CoreMofVariant("fsr", children=(Leaf("fsr"),)).assign(structures)
        tensor([[False,  True,  True]])
    """

    variant: str

    VARIANTS: ClassVar[tuple[str, ...]] = ("asr", "fsr", "ion", "ncr")

    def __post_init__(self):
        if self.variant not in self.VARIANTS:
            raise ValueError(
                f'unknown variant "{self.variant}", must be one of '
                f"{list(self.VARIANTS)}"
            )

        if len(self.children) > 1:
            raise ValueError(f"{self!r} has one child, not {len(self.children)}")

    def assign(self, structures: Structures) -> Bool[torch.Tensor, "1 n_struct"]:
        variant = ByProperty.read(structures, "variant", self)

        return (variant == self.VARIANTS.index(self.variant)).unsqueeze(0)
