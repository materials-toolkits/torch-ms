"""The outputs of a pipeline on a dataset, as datasets: what dataset.select gives.

See torchms.data.loader.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping

import torch
from jaxtyping import Int

from torchms.data.loader.node import Node
from torchms.data.loader.selections import Dataset, Selections


class Outputs(Mapping[str, Dataset]):
    """The datasets of the outputs of a pipeline, by the names of its Output nodes.

    Made by dataset.select(pipeline) and load_dataset(..., select=pipeline).
    outputs["train"] is a subset of the dataset: it is read like it, and given
    to auto_loader as it is.

    Attributes:
        dataset: The dataset selected.
        selections: The selections of the pipeline: the indices of each output
            in the dataset, and the nodes which selected them.

    Examples:
        >>> from torchms.data.batching import Structures
        >>> from torchms.data.loader import Output, Part, Split
        >>> from torchms.data.memory import InMemoryDataset
        >>> dataset = InMemoryDataset(Structures.collate([Structures.water()] * 10))
        >>> split = Split(Part(Output("train"), 0.8), Part(Output("test"), 0.2))
        >>> outputs = dataset.select(split, cache=False)
        >>> list(outputs), len(outputs["train"]), outputs.indices("test")
        (['train', 'test'], 8, tensor([2, 6]))
    """

    def __init__(self, dataset: Dataset, selections: Selections):
        self.dataset = dataset
        self.selections = selections

    @classmethod
    def of(
        cls,
        dataset: Dataset,
        pipeline: Node | str | os.PathLike,
        cache: str | os.PathLike | bool = True,
    ) -> Outputs:
        """The outputs of a pipeline on a dataset, see HDF5Dataset.select.

        Args:
            dataset: The dataset to select.
            pipeline: The pipeline, or the path of its YAML file (Node.save).
            cache: The JSON file of the selections, see Node.selections.

        Raises:
            TypeError: If the pipeline is neither a node nor a path.
        """
        if isinstance(pipeline, (str, os.PathLike)):
            pipeline = Node.load(pipeline)

        if not isinstance(pipeline, Node):
            raise TypeError(
                f"a pipeline is a node or the path of its YAML file, not "
                f"{type(pipeline).__name__}"
            )

        return cls(dataset, pipeline.selections(dataset, cache))

    def __getitem__(self, name: str) -> Dataset:
        """The dataset of an output: the structures it selected, in their order.

        Raises:
            KeyError: If the pipeline has no output of this name.
        """
        return self.dataset.subset(self.indices(name))

    def indices(self, name: str) -> Int[torch.Tensor, "n"]:
        """Positions of the structures of an output in the dataset, ascending.

        Raises:
            KeyError: If the pipeline has no output of this name.
        """
        if name not in self.selections:
            raise KeyError(
                f'the pipeline has no output "{name}", must be one of '
                f"{self.selections.names()}"
            )

        return self.selections[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.selections.names())

    def __len__(self) -> int:
        return len(self.selections.names())

    def __repr__(self) -> str:
        sizes = ", ".join(
            f"{name}: {len(self.selections.selections[name])}" for name in self
        )

        return f"Outputs({sizes})"
