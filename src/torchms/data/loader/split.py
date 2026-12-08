"""Split: a random split of a selection, in training, validation and test sets.

See torchms.data.loader.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from jaxtyping import Int

from torchms.data.loader.config import LoaderConfig
from torchms.data.loader.node import Dataset, Node
from torchms.data.loader.selections import Selection


@dataclass(frozen=True)
class Split(Node):
    """Cut the selection at random in parts of given fractions, one per child.

    The structures are not read: the parts depend only on the number of
    structures of the selection, the fractions and the seed, see parts.
    Every structure of the selection goes to one child and only one.

    The same selection, fractions and seed give the same parts with the same
    version of torch. The selections are kept in their file, see
    Node.select, to keep them for good.

    Attributes:
        fractions: Share of the selection given to each child, in their
            order: positive numbers which sum to 1.
        seed: Seed of the random order of the structures.

    Examples:
        >>> from torchms.data.loader import Leaf
        >>> split = Split((0.8, 0.2), children=(Leaf("train"), Leaf("test")))
        >>> split.routes()["test"]
        ('Split(fractions=(0.8, 0.2), seed=0)[1]',)
    """

    fractions: tuple[float, ...]
    seed: int = 0

    def __post_init__(self):
        shares = torch.tensor(self.fractions, dtype=torch.float64)

        if len(shares) == 0 or bool((shares <= 0).any()):
            raise ValueError("the fractions of a split must be positive")

        if abs(float(shares.sum()) - 1.0) > 1e-6:
            raise ValueError(
                f"the fractions of a split must sum to 1, not {float(shares.sum())}"
            )

        # a split is built without its children when it is loaded, see
        # Node.from_mapping, and given them after
        if self.children and len(self.children) != len(self.fractions):
            raise ValueError(
                f"a split of {len(self.fractions)} fractions must have "
                f"{len(self.fractions)} children, not {len(self.children)}"
            )

    def parts(self, num_structures: int) -> list[Int[torch.Tensor, "n_part"]]:
        """Positions of the structures of each part, in a selection of a size.

        The structures are drawn in a random order, which is cut at the
        fractions: the last part takes what the rounding of the others leaves.

        Args:
            num_structures: Number of structures of the selection.

        Returns:
            The positions of each part, on the CPU, in ascending order.

        Examples:
            >>> train, val, test = Split((0.8, 0.1, 0.1)).parts(10)
            >>> len(train), len(val), len(test)
            (8, 1, 1)
            >>> torch.cat([train, val, test]).sort().values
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
            zip(self.children, self.parts(len(selection)))
        ):
            part = Selection(
                selection.indices[local], self.child_steps(selection.steps, index)
            )
            results.update(child.evaluate(dataset, config, device, part))

        return results
