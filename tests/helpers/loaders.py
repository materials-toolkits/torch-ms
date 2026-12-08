"""auto_loader of one dataset, as a test asks for it."""

from __future__ import annotations

from typing import Any

import torch

from torchms.data import AutoLoader, LoaderSet, Source, auto_loader
from torchms.data.datasets import DatasetLike


class Loaders:
    """Loaders of the tests."""

    @staticmethod
    def one(
        source: DatasetLike | Source,
        device: torch.device | str | None = None,
        probe: bool = True,
        **options: Any,
    ) -> AutoLoader:
        """The loader of one dataset: a published name, a path, a Source or an object.

        A dataset object is the source "data".

        Args:
            source: The dataset.
            device: Device of the batches.
            probe: See auto_loader.
            **options: The settings of its LoaderSet.
        """
        if not isinstance(source, (str, Source)):
            source = Source(source, name="data")

        return auto_loader(source, LoaderSet(**options), device=device, probe=probe)
