"""ByProperty: a child per value of a property; StandardSplit, the published split.

See torchms.data.selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Bool

from torchms.data.batching import Structures
from torchms.data.selection.node import Node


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
        >>> from torchms.data.selection import Leaf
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

    def assign(
        self, structures: Structures
    ) -> Bool[torch.Tensor, "n_children n_struct"]:
        if self.name not in structures.properties:
            raise ValueError(
                f'the structures have no property "{self.name}", which {self!r} '
                f"reads: {sorted(structures.properties)}"
            )

        given = structures.properties[self.name]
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
    train = pipeline.select("mp-20").subset("train")
    ```

    Attributes:
        name: Name of the property, "split".
        values: None, the parts in their order.

    Examples:
        >>> from torchms.data.selection import Leaf
        >>> StandardSplit(children=(Leaf("train"), Leaf("test"))).routes()["test"]
        ("StandardSplit(name='split', values=None)[1]",)
    """

    name: str = "split"
