"""Split: a random split of a selection, in training, validation and test sets.

See torchms.data.loader.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from jaxtyping import Int

from torchms.config import InvalidConfig, _build
from torchms.data.loader.config import LoaderConfig
from torchms.data.loader.node import Dataset, Node
from torchms.data.loader.selections import Selection


@dataclass(frozen=True)
class Part:
    """A child of a Split, with the share of the selection it is given.

    Attributes:
        node: The child.
        fraction: Share of the selection given to it, positive.

    Examples:
        >>> from torchms.data.loader import Output
        >>> Part(Output("train"), 0.8).to_mapping()
        {'node': 'train', 'fraction': 0.8}
    """

    node: Node
    fraction: float

    def __post_init__(self):
        if not isinstance(self.node, Node):
            raise TypeError(f"the node of a part is a node, not {self.node!r}")

        # not "<= 0": NaN is refused too
        if not self.fraction > 0:  # pylint: disable=unnecessary-negation
            raise ValueError(
                f"the fraction of a part must be positive, not {self.fraction}"
            )

        object.__setattr__(self, "fraction", float(self.fraction))

    def to_mapping(self) -> dict[str, Any]:
        """The part as YAML writes it: its node and its fraction."""
        return {"node": self.node.to_mapping(), "fraction": self.fraction}

    @staticmethod
    def from_mapping(value: Any, where: str) -> Part:
        """A part from what YAML reads, see to_mapping.

        Raises:
            InvalidConfig: If the value is not a node and a fraction.
        """
        if not isinstance(value, Mapping) or set(value) != {"node", "fraction"}:
            raise InvalidConfig(f'"{where}" must be a node and a fraction')

        return Part(
            Node.from_mapping(value["node"], f"{where}.node"),
            _build(float, value["fraction"], f"{where}.fraction"),
        )


@dataclass(frozen=True)
class Split(Node):
    """Cut the selection at random in parts of given fractions, one per child.

    Each child is given with its fraction, as a Part: Split(Part(Output("train"),
    0.8), Part(Output("val"), 0.1), Part(Output("test"), 0.1)).

    The structures are not read: the parts depend only on the number of
    structures of the selection, the fractions and the seed, see positions.
    Every structure of the selection goes to one child and only one.

    The same selection, fractions and seed give the same parts with the same
    version of torch. The selections are kept in their file, see
    Node.selections, to keep them for good.

    Attributes:
        parts: The children with their fractions, in their order: the
            fractions sum to 1.
        seed: Seed of the random order of the structures.

    Examples:
        >>> from torchms.data.loader import Output
        >>> split = Split(Part(Output("train"), 0.8), Part(Output("test"), 0.2))
        >>> split
        Split(fractions=(0.8, 0.2), seed=0)
        >>> split.routes()["test"]
        ('Split(fractions=(0.8, 0.2), seed=0)[1]',)
    """

    parts: tuple[Part, ...] = field(repr=False)
    seed: int = 0

    def __init__(self, *parts: Part, seed: int = 0):
        if len(parts) == 0:
            raise ValueError("a split must have parts")

        for part in parts:
            if not isinstance(part, Part):
                raise TypeError(
                    f"the children of a split are given with their fractions, "
                    f"Part(node, fraction), not {part!r}"
                )

        total = sum(part.fraction for part in parts)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"the fractions of a split must sum to 1, not {total}")

        object.__setattr__(self, "parts", tuple(parts))
        object.__setattr__(self, "seed", seed)

    def __repr__(self) -> str:
        # the key of the parts in the files of selections: kept as it is
        return f"Split(fractions={self.fractions!r}, seed={self.seed!r})"

    @property
    def fractions(self) -> tuple[float, ...]:
        """Share of the selection given to each child, in their order."""
        return tuple(part.fraction for part in self.parts)

    @property
    def children(self) -> tuple[Node, ...]:
        return tuple(part.node for part in self.parts)

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        others = {name: value for name, value in settings.items() if name != "parts"}
        written = Node.listed(settings.get("parts"), f"{where}.parts")
        parts = [
            Part.from_mapping(item, f"{where}.parts[{index}]")
            for index, item in enumerate(written)
        ]

        return cls(*parts, **cls.read_settings(others, where))

    def positions(self, num_structures: int) -> list[Int[torch.Tensor, "n_part"]]:
        """Positions of the structures of each part, in a selection of a size.

        The structures are drawn in a random order, which is cut at the
        fractions: the last part takes what the rounding of the others leaves.

        Args:
            num_structures: Number of structures of the selection.

        Returns:
            The positions of each part, on the CPU, in ascending order.

        Examples:
            >>> from torchms.data.loader import Output
            >>> split = Split(Part(Output("train"), 0.8), Part(Output("test"), 0.2))
            >>> train, test = split.positions(10)
            >>> len(train), len(test)
            (8, 2)
            >>> torch.cat([train, test]).sort().values
            tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        """
        shares = torch.tensor(self.fractions, dtype=torch.float64)

        generator = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(num_structures, generator=generator)

        # where the order is cut: the last part ends with the last structure
        ends = (torch.cumsum(shares, dim=0) * num_structures + 1e-9).floor().long()
        ends[-1] = num_structures
        sizes = torch.diff(ends, prepend=torch.zeros(1, dtype=torch.int64))

        return [part.sort().values for part in order.split(sizes.tolist())]

    def evaluate(
        self,
        dataset: Dataset,
        config: LoaderConfig,
        device: torch.device,
        selection: Selection,
    ) -> dict[str, Selection]:
        results: dict[str, Selection] = {}
        for index, (child, local) in enumerate(
            zip(self.children, self.positions(len(selection)))
        ):
            part = Selection(
                selection.indices[local], self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, device, part))

        return results
