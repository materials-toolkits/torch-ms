"""Nodes which give back the files a dataset was published in.

Each published dataset is one file, all.hdf5. What other files held before is
a property of its structures, which a node of this module reads:

| Datasets | Property | Node |
|---|---|---|
| perov-5, carbon-24, mp-20, mpts-52, alex-mp-20 | split | StandardSplit |
| lematerial, oqmd | unique | Unique |
| core-mof, core-mof-2024 | variant | CoreMofVariant |

See torchms.data.selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from jaxtyping import Bool

from torchms.data.batching import Structures
from torchms.data.selection.node import Filter
from torchms.data.selection.property import ByProperty


@dataclass(frozen=True)
class StandardSplit(ByProperty):
    """Give back the published split of a dataset: train, val and test of mp-20.

    The structures of a dataset published in parts have the property "split",
    the position of their part (0 for train, 1 for val, 2 for test). A child
    per part, in their order: two for alex-mp-20, which has no test set.

    ```python
    dataset = load_dataset("mp-20")
    pipeline = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
    train = pipeline.select(dataset).subset("train")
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


@dataclass(frozen=True)
class Published(Filter):
    """A Filter on a property of a published dataset, checked to be there."""

    def property(self, structures: Structures, name: str) -> torch.Tensor:
        """The property of the structures which the node reads.

        Raises:
            ValueError: If the structures do not have it.
        """
        if name not in structures.properties:
            raise ValueError(
                f'the structures have no property "{name}", which {self!r} reads: '
                f"{sorted(structures.properties)}"
            )

        return structures.properties[name]


@dataclass(frozen=True)
class Unique(Published):
    """Keep one structure per group of duplicates: the unique file of a dataset.

    The structures of lematerial and oqmd have the property "unique", 1 for
    the structure kept among its duplicates, 0 for the others: the one of
    lowest energy per atom among the structures with the same fingerprint
    (lematerial), among the entries marked as duplicates by OQMD (oqmd).

    ```python
    dataset = load_dataset("lematerial")
    unique = Unique(children=(Leaf("unique"),)).select(dataset).subset("unique")
    ```

    Examples:
        >>> from torchms.data.selection import Leaf
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["unique"] = torch.tensor([1.0, 0.0, 1.0])
        >>> Unique(children=(Leaf("unique"),)).mask(structures)
        tensor([ True, False,  True])
    """

    def mask(self, structures: Structures) -> Bool[torch.Tensor, "n_struct"]:
        return self.property(structures, "unique") == 1


@dataclass(frozen=True)
class CoreMofVariant(Published):
    """Keep the structures of a variant of CoRE MOF: asr, fsr, ion or ncr.

    The structures of core-mof and core-mof-2024 have the property "variant",
    the position of their variant in VARIANTS: all solvent removed (asr), free
    solvent removed (fsr), and for core-mof-2024 their ions (ion) and the
    structures which are not computation-ready (ncr). The same MOF is in
    several variants: pick one, or several in a Branch.

    ```python
    dataset = load_dataset("core-mof")
    fsr = CoreMofVariant("fsr", children=(Leaf("fsr"),)).select(dataset).subset("fsr")
    ```

    Attributes:
        variant: Name of the variant kept.
        VARIANTS: The variants, in the order of the values of the property.

    Examples:
        >>> from torchms.data.selection import Leaf
        >>> structures = Structures.collate([Structures.diamond()] * 3)
        >>> structures.properties["variant"] = torch.tensor([0.0, 1.0, 1.0])
        >>> CoreMofVariant("fsr", children=(Leaf("fsr"),)).mask(structures)
        tensor([False,  True,  True])
    """

    variant: str

    VARIANTS: ClassVar[tuple[str, ...]] = ("asr", "fsr", "ion", "ncr")

    def __post_init__(self):
        if self.variant not in self.VARIANTS:
            raise ValueError(
                f'unknown variant "{self.variant}", must be one of '
                f"{list(self.VARIANTS)}"
            )

    def mask(self, structures: Structures) -> Bool[torch.Tensor, "n_struct"]:
        value = self.VARIANTS.index(self.variant)
        return self.property(structures, "variant") == value
