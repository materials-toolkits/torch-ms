"""Aliases of the preprocessed datasets published on Hugging Face.

Each dataset has a name and one HDF5 file per split:

| Name | Repository | Splits |
|---|---|---|
| perov-5 | materials-toolkits/perov-5 | train, val, test, all |
| carbon-24 | materials-toolkits/carbon-24 | train, val, test, all |
| mp-20 | materials-toolkits/mp-20 | train, val, test, all |
| mpts-52 | materials-toolkits/mpts-52 | train, val, test, all |
| alex-mp-20 | materials-toolkits/alex-mp-20 | train, val, all |
| materials-project | materials-toolkits/materials-project | all |
| oqmd | materials-toolkits/oqmd | all, unique |
| lematerial | materials-toolkits/lematerial | all, unique |
| qmof | materials-toolkits/qmof | all |
| core-mof | materials-toolkits/core-mof | asr, fsr |
| core-mof-2024 | materials-toolkits/core-mof-2024 | asr, fsr, ion, ncr |
| qm9 | materials-toolkits/qm9 | all |
| zinc250k | materials-toolkits/zinc250k | all |

The first eight are inorganic crystals, qmof, core-mof and core-mof-2024 hold
metal-organic frameworks, qm9 and zinc250k organic molecules, which are not periodic. They
all have the same format and can be loaded together, see auto_loader.

The default split of a dataset is its first one. A split can be given with the
name, as "mp-20/test".

The first five are published in parts, a training, a validation and a test
set, and merged in all: each structure of all has the property "split", the
position of its part in DatasetAlias.parts. StandardSplit gives the parts back
(see torchms.data.selection), after a filter of the whole dataset for
instance.

```python
from torchms.data import load_dataset

dataset = load_dataset("mp-20", "train")
dataset = load_dataset("lematerial/unique")
```
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch

from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset

HUB_URL = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class DatasetAlias:
    """Location of a published dataset.

    Attributes:
        repo_id: Hugging Face dataset repository.
        splits: Name of its splits, the first one is the default. The file of
            a split is "<split>.hdf5".
        description: Content of the dataset.
        license: License of the data, None when it is the one of its source,
            given on the page of the dataset.
        parts: The splits which are parts of the dataset, merged in the split
            "all", in the order of the values of its property "split". Empty
            for a dataset which is not published in parts.
    """

    repo_id: str
    splits: tuple[str, ...]
    description: str
    license: str | None = None
    parts: tuple[str, ...] = ()


_CDVAE_PARTS = ("train", "val", "test")

DATASETS: dict[str, DatasetAlias] = {
    "perov-5": DatasetAlias(
        "materials-toolkits/perov-5",
        (*_CDVAE_PARTS, "all"),
        "18,928 perovskites with 5 atoms (CDVAE): formation energy, band gap",
        parts=_CDVAE_PARTS,
    ),
    "carbon-24": DatasetAlias(
        "materials-toolkits/carbon-24",
        (*_CDVAE_PARTS, "all"),
        "10,153 carbon structures with 6 to 24 atoms (CDVAE): total energy",
        parts=_CDVAE_PARTS,
    ),
    "mp-20": DatasetAlias(
        "materials-toolkits/mp-20",
        (*_CDVAE_PARTS, "all"),
        "45,229 structures of the Materials Project with at most 20 atoms (CDVAE): "
        "formation energy, energy above hull, band gap",
        parts=_CDVAE_PARTS,
    ),
    "mpts-52": DatasetAlias(
        "materials-toolkits/mpts-52",
        (*_CDVAE_PARTS, "all"),
        "40,476 experimental structures of the Materials Project with at most 52 "
        "atoms, split by the year of their first publication (MPTS-52, as "
        "released with DiffCSP): formation energy, energy above hull",
        parts=_CDVAE_PARTS,
    ),
    "alex-mp-20": DatasetAlias(
        "materials-toolkits/alex-mp-20",
        ("train", "val", "all"),
        "675,204 structures of Alexandria and MP-20 with at most 20 atoms and at "
        "most 0.1 eV/atom above the hull, relaxed with PBE: the training set of "
        "MatterGen (Alex-MP-20); energy above hull, band gap; properties: space "
        "group, bulk moduli, magnetic density, HHI score",
        "CC BY 4.0",
        parts=("train", "val"),
    ),
    "materials-project": DatasetAlias(
        "materials-toolkits/materials-project",
        ("all",),
        "271,325 structures of the Materials Project 2026.09.28: total energy, "
        "formation energy, energy above hull, band gap",
    ),
    "oqmd": DatasetAlias(
        "materials-toolkits/oqmd",
        ("all", "unique"),
        "OQMD v1.8, 1,407,269 structures (all) or 1,259,553 without its duplicates "
        "(unique): total energy, formation energy, stability, band gap",
    ),
    "lematerial": DatasetAlias(
        "materials-toolkits/lematerial",
        ("all", "unique"),
        "LeMat-Bulk compatible_pbe, 5,335,299 structures (all) or 4,927,038 with one "
        "structure per fingerprint (unique): total energy, energy above hull",
    ),
    "qmof": DatasetAlias(
        "materials-toolkits/qmof",
        ("all",),
        "QMOF Database v18, 20,372 metal-organic frameworks relaxed with "
        "PBE-D3(BJ), 17 to 500 atoms: total energy, band gap; properties: band "
        "gap with HLE17, HSE06* and HSE06, pore diameters, density",
        "CC BY 4.0",
    ),
    "core-mof": DatasetAlias(
        "materials-toolkits/core-mof",
        ("asr", "fsr"),
        "CoRE MOF 2019, experimental metal-organic frameworks, 12,020 with all "
        "solvent removed (asr) or 7,061 with free solvent removed (fsr), up to "
        "10,560 atoms, no energy; properties: pore diameters, surface areas, "
        "void fraction, density",
        "CC BY 4.0",
    ),
    "core-mof-2024": DatasetAlias(
        "materials-toolkits/core-mof-2024",
        ("asr", "fsr", "ion", "ncr"),
        "CoRE MOF 2024, public part: experimental metal-organic frameworks, "
        "computation-ready with all solvent removed (asr, 1,371), free solvent "
        "removed (fsr, 1,191) or their ions (ion, 100), and 1,826 which are not "
        "computation-ready (ncr), no energy; properties: pore diameters, surface "
        "areas, void fraction, predicted stabilities",
        "CC BY 4.0",
    ),
    "qm9": DatasetAlias(
        "materials-toolkits/qm9",
        ("all",),
        "QM9, 133,885 organic molecules with at most 9 heavy atoms (C, N, O, F), "
        "not periodic: total energy (U0), HOMO-LUMO gap as band gap; properties: "
        "the other targets of QM9 and the atomization energies",
        "CC0",
    ),
    "zinc250k": DatasetAlias(
        "materials-toolkits/zinc250k",
        ("all",),
        "ZINC250k, 249,427 drug-like organic molecules, not periodic, with one "
        "conformer generated with RDKit (not from the source), no energy; "
        "properties: logP, QED, SAS",
    ),
}


def available_datasets() -> dict[str, tuple[str, ...]]:
    """Names of the datasets and of their splits, the default split first.

    Examples:
        >>> available_datasets()["oqmd"]
        ('all', 'unique')
    """
    return {name: DATASETS[name].splits for name in sorted(DATASETS)}


def resolve(name: str, split: str | None = None) -> tuple[str, str]:
    """Get the repository and the file of a split of a dataset.

    Args:
        name: Name of the dataset, or "<name>/<split>". Upper case and "_"
            are accepted for "-".
        split: Split of the dataset, its first one by default.

    Returns:
        Hugging Face dataset repository and name of the file in it.

    Raises:
        KeyError: If the dataset or the split is unknown.
        ValueError: If the split is given with the name and as an argument.

    Examples:
        >>> resolve("mp-20", "test")
        ('materials-toolkits/mp-20', 'test.hdf5')
        >>> resolve("lematerial/unique")
        ('materials-toolkits/lematerial', 'unique.hdf5')
    """
    if "/" in name:
        if split is not None:
            raise ValueError(f'the split is given twice: "{name}" and "{split}"')
        name, split = name.split("/", maxsplit=1)

    key = name.lower().replace("_", "-")
    if key not in DATASETS:
        raise KeyError(f'unknown dataset "{name}", must be one of {sorted(DATASETS)}')

    alias = DATASETS[key]
    if split is None:
        split = alias.splits[0]
    if split not in alias.splits:
        raise KeyError(
            f'unknown split "{split}" of {key}, must be one of {list(alias.splits)}'
        )

    return alias.repo_id, f"{split}.hdf5"


def dataset_url(name: str, split: str | None = None, revision: str = "main") -> str:
    """URL of the file of a split of a dataset.

    Examples:
        >>> dataset_url("oqmd", "unique")
        'https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/unique.hdf5'
    """
    repo_id, filename = resolve(name, split)
    return f"{HUB_URL}/{repo_id}/resolve/{revision}/{filename}"


def load_dataset(
    name: str,
    split: str | None = None,
    transform: Callable[[Structures], Structures] | None = None,
    filter: (  # pylint: disable=redefined-builtin
        Callable[[Structures], torch.Tensor] | None
    ) = None,
    **kwargs: Any,
) -> HDF5Dataset:
    """Load a published dataset by its name, downloaded on the first call.

    Requires huggingface_hub (pip install torchms[hub]).

    Args:
        name: Name of the dataset, or "<name>/<split>", see available_datasets.
        split: Split of the dataset, its first one by default.
        transform: Optional transform to apply to structures.
        filter: Optional condition on the structures kept, a
            torchms.data.filters.Filter for instance: the dataset is then a
            subset of the one published.
        **kwargs: Forwarded to huggingface_hub.hf_hub_download (revision,
            token, cache_dir, ...).

    Raises:
        KeyError: If the dataset or the split is unknown.
    """
    repo_id, filename = resolve(name, split)
    return HDF5Dataset.from_hub(
        repo_id, filename, transform=transform, filter=filter, **kwargs
    )
