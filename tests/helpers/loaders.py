"""auto_loader of one dataset, as a test asks for it."""

from __future__ import annotations

from typing import Any

import torch

from torchms.data import AutoLoader, auto_loader
from torchms.data.datasets import DatasetLike


class Loaders:
    """Loaders of the tests."""

    @staticmethod
    def one(
        source: DatasetLike,
        device: torch.device | str | None = None,
        probe: bool = True,
        **options: Any,
    ) -> AutoLoader:
        """The loader of one dataset: a published name, a path or an object.

        Args:
            source: The dataset.
            device: Device of the batches.
            probe: See auto_loader.
            **options: The other arguments of auto_loader, batch_size first.
        """
        return auto_loader(source, device=device, probe=probe, **options)
