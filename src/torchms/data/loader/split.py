"""Split: a random split of a selection, in training, validation and test sets.

See torchms.data.loader.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from jaxtyping import Int

from torchms.config import InvalidConfig
from torchms.data.loader.config import LoaderConfig
from torchms.data.loader.node import Dataset, Node
from torchms.data.loader.selections import Selection


@dataclass(frozen=True)
class Split(Node):
    """Cut the selection at random in parts of given ratios, one per child.

    The children, then the ratio of the selection given to each one, in their
    order: Split(Output("train"), Output("val"), Output("test"),
    ratios=(0.8, 0.1, 0.1)).

    The structures are not read: the parts depend only on the number of
    structures of the selection, the ratios and the seed, see positions.
    Every structure of the selection goes to one child and only one.

    The same selection, ratios and seed give the same parts with the same
    version of torch. The selections are kept in their file, see
    Node.selections, to keep them for good.

    Attributes:
        nodes: The children, one per ratio in their order.
        ratios: Share of the selection given to each child, positive and
            summing to 1.
        seed: Seed of the random order of the structures.

    Examples:
        >>> from torchms.data.loader import Output
        >>> split = Split(Output("train"), Output("test"), ratios=(0.8, 0.2))
        >>> split
        Split(ratios=(0.8, 0.2), seed=0)
        >>> split.routes()["test"]
        (('Split(fractions=(0.8, 0.2), seed=0)[1]',),)
        >>> split.to_mapping()["torchms.data.loader.split.Split"]
        {'ratios': [0.8, 0.2], 'seed': 0, 'nodes': ['train', 'test']}
    """

    nodes: tuple[Node, ...] = field(repr=False)
    ratios: tuple[float, ...]
    seed: int = 0

    def __init__(self, *nodes: Node, ratios: Sequence[float], seed: int = 0):
        nodes = Node.checked_nodes(nodes, "Split")

        if isinstance(ratios, (str, bytes)) or not isinstance(ratios, Sequence):
            raise TypeError(f"the ratios of a split are a sequence, not {ratios!r}")
        ratios = tuple(float(ratio) for ratio in ratios)

        if len(ratios) != len(nodes):
            raise ValueError(
                f"a split has one ratio per child: {len(nodes)} children, "
                f"{len(ratios)} ratios"
            )

        # not "<= 0": NaN is refused too
        if not all(ratio > 0 for ratio in ratios):
            raise ValueError(f"the ratios of a split must be positive, not {ratios}")

        total = sum(ratios)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"the ratios of a split must sum to 1, not {total}")

        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "ratios", ratios)
        object.__setattr__(self, "seed", seed)

    def __repr__(self) -> str:
        return f"Split(ratios={self.ratios!r}, seed={self.seed!r})"

    def key(self, child: int) -> str:
        # the key of the parts in the files of selections: kept as it is, the
        # ratios were called fractions, so that the digests and the files of
        # the selections made before stay valid
        return f"Split(fractions={self.ratios!r}, seed={self.seed!r})[{child}]"

    @property
    def children(self) -> tuple[Node, ...]:
        return self.nodes

    @classmethod
    def from_settings(cls, settings: Mapping[str, Any], where: str) -> Node:
        read = cls.read_settings(settings, where)
        missing = sorted({"nodes", "ratios"} - set(read))
        if missing:
            raise InvalidConfig(f'missing fields {missing} in "{where}"')

        return cls(*read.pop("nodes"), **read)

    def positions(self, num_structures: int) -> list[Int[torch.Tensor, "n_part"]]:
        """Positions of the structures of each part, in a selection of a size.

        The structures are drawn in a random order, which is cut at the
        ratios: the last part takes what the rounding of the others leaves.

        Args:
            num_structures: Number of structures of the selection.

        Returns:
            The positions of each part, on the CPU, in ascending order.

        Examples:
            >>> from torchms.data.loader import Output
            >>> split = Split(Output("train"), Output("test"), ratios=(0.8, 0.2))
            >>> train, test = split.positions(10)
            >>> len(train), len(test)
            (8, 2)
            >>> torch.cat([train, test]).sort().values
            tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        """
        shares = torch.tensor(self.ratios, dtype=torch.float64)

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
                selection.indices[local], (self.child_steps(selection.steps, index),)
            )
            results = Selection.merged(
                results, child.evaluate(dataset, config, device, part)
            )

        return results
