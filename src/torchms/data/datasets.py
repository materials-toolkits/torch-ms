"""Aliases of the preprocessed datasets published on Hugging Face.

Each dataset has a name and is one HDF5 file, all.hdf5 of the repository
materials-toolkits/<name>:

| Name | Published files, given back by |
|---|---|
| perov-5 | train, val, test: StandardSplit |
| carbon-24 | train, val, test: StandardSplit |
| mp-20 | train, val, test: StandardSplit |
| mpts-52 | train, val, test: StandardSplit |
| alex-mp-20 | train, val: StandardSplit |
| materials-project | |
| oqmd | unique: Keep(Unique()) |
| lematerial | unique: Keep(Unique()) |
| qmof | |
| core-mof | asr, fsr: Keep(CoreMofVariant(...)) |
| core-mof-2024 | asr, fsr, ion, ncr: Keep(CoreMofVariant(...)) |
| qm9 | |
| zinc250k | |

The first eight are inorganic crystals, qmof, core-mof and core-mof-2024 hold
metal-organic frameworks, qm9 and zinc250k organic molecules, which are not
periodic. They all have the same format and can be loaded together, see
auto_loader.

The name is all a dataset needs: auto_loader("mp-20", LoaderSet(128)) gives
its batches,
and a pipeline of torchms.data.selection selects from it,
pipeline.select("mp-20"). Both download it on the first call.

What a dataset was published in, several files, is a property of its
structures: the part of each structure of mp-20 (train, val, test), whether a
structure of lematerial is kept without its duplicates, the variant of a
structure of core-mof. A pipeline gives each one back:

```python
from torchms.data.selection import Leaf, StandardSplit

split = StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))
train = split.select("mp-20").subset("train")
train, val = auto_loader(
    Source("mp-20", split),
    [LoaderSet(128, parts=["mp-20/train"]), LoaderSet(512, parts=["mp-20/val"])],
)
```

load_dataset is not needed to train or to select. It is there to look at a
dataset, its size and some of its structures, and to turn off what is chosen
for you: a revision or a token of Hugging Face, a transform of your own, your
own DataLoader. What it loads is given to Node.select as it is, and to
auto_loader as Source(dataset, name="mp-20").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, ClassVar


from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset

HUB_URL = "https://huggingface.co/datasets"


@dataclass(frozen=True)
class DatasetAlias:
    """Location of a published dataset.

    Attributes:
        repo_id: Hugging Face dataset repository.
        description: Content of the dataset.
        license: License of the data, None when it is the one of its source,
            given on the page of the dataset.
        files: The other files of its repository, "<file>.hdf5", which the
            dataset was published in before all.hdf5 and which given_by
            gives back: in the order of the values of its property for
            StandardSplit and CoreMofVariant. Empty for a dataset published
            in one file.
        given_by: What gives them back, reading the property: the node
            "StandardSplit" of torchms.data.selection, or the condition
            "Unique" or "CoreMofVariant" of torchms.data, kept by a Keep.
            Empty for a dataset published in one file.
        FILE: The file of every dataset in its repository.
    """

    repo_id: str
    description: str
    license: str | None = None
    files: tuple[str, ...] = ()
    given_by: str = ""

    FILE: ClassVar[str] = "all.hdf5"

    def pipeline(self, file: str) -> str:
        """The pipeline which gives back one of the files, as it is written.

        Examples:
            >>> DATASETS["core-mof"].pipeline("fsr")
            'Keep(CoreMofVariant("fsr"), children=(Leaf("fsr"),))'
            >>> DATASETS["mp-20"].pipeline("val")
            'StandardSplit(children=(Leaf("train"), Leaf("val"), Leaf("test")))'
        """
        if self.given_by == "StandardSplit":
            leaves = ", ".join(f'Leaf("{name}")' for name in self.files)
            return f"StandardSplit(children=({leaves}))"

        condition = (
            "Unique()" if self.given_by == "Unique" else f'{self.given_by}("{file}")'
        )

        return f'Keep({condition}, children=(Leaf("{file}"),))'


_PARTS = ("train", "val", "test")

DATASETS: dict[str, DatasetAlias] = {
    "perov-5": DatasetAlias(
        "materials-toolkits/perov-5",
        "18,928 perovskites with 5 atoms (CDVAE): formation energy, band gap",
        files=_PARTS,
        given_by="StandardSplit",
    ),
    "carbon-24": DatasetAlias(
        "materials-toolkits/carbon-24",
        "10,153 carbon structures with 6 to 24 atoms (CDVAE): total energy",
        files=_PARTS,
        given_by="StandardSplit",
    ),
    "mp-20": DatasetAlias(
        "materials-toolkits/mp-20",
        "45,229 structures of the Materials Project with at most 20 atoms (CDVAE): "
        "formation energy, energy above hull, band gap",
        files=_PARTS,
        given_by="StandardSplit",
    ),
    "mpts-52": DatasetAlias(
        "materials-toolkits/mpts-52",
        "40,476 experimental structures of the Materials Project with at most 52 "
        "atoms, split by the year of their first publication (MPTS-52, as "
        "released with DiffCSP): formation energy, energy above hull",
        files=_PARTS,
        given_by="StandardSplit",
    ),
    "alex-mp-20": DatasetAlias(
        "materials-toolkits/alex-mp-20",
        "675,204 structures of Alexandria and MP-20 with at most 20 atoms and at "
        "most 0.1 eV/atom above the hull, relaxed with PBE: the training set of "
        "MatterGen (Alex-MP-20); energy above hull, band gap; properties: space "
        "group, bulk moduli, magnetic density, HHI score",
        "CC BY 4.0",
        files=("train", "val"),
        given_by="StandardSplit",
    ),
    "materials-project": DatasetAlias(
        "materials-toolkits/materials-project",
        "271,325 structures of the Materials Project 2026.09.28: total energy, "
        "formation energy, energy above hull, band gap",
    ),
    "oqmd": DatasetAlias(
        "materials-toolkits/oqmd",
        "OQMD v1.8, 1,407,269 structures, 1,259,553 without the duplicates marked "
        "by OQMD (property unique): total energy, formation energy, stability, "
        "band gap",
        files=("unique",),
        given_by="Unique",
    ),
    "lematerial": DatasetAlias(
        "materials-toolkits/lematerial",
        "LeMat-Bulk compatible_pbe, 5,335,299 structures, 4,927,038 with one "
        "structure per fingerprint (property unique): total energy, energy above "
        "hull",
        files=("unique",),
        given_by="Unique",
    ),
    "qmof": DatasetAlias(
        "materials-toolkits/qmof",
        "QMOF Database v18, 20,372 metal-organic frameworks relaxed with "
        "PBE-D3(BJ), 17 to 500 atoms: total energy, band gap; properties: band "
        "gap with HLE17, HSE06* and HSE06, pore diameters, density",
        "CC BY 4.0",
    ),
    "core-mof": DatasetAlias(
        "materials-toolkits/core-mof",
        "CoRE MOF 2019, experimental metal-organic frameworks, 12,020 with all "
        "solvent removed (asr) and 7,061 with free solvent removed (fsr), the "
        "property variant, up to 10,560 atoms, no energy; properties: pore "
        "diameters, surface areas, void fraction, density",
        "CC BY 4.0",
        files=("asr", "fsr"),
        given_by="CoreMofVariant",
    ),
    "core-mof-2024": DatasetAlias(
        "materials-toolkits/core-mof-2024",
        "CoRE MOF 2024, public part: experimental metal-organic frameworks, "
        "computation-ready with all solvent removed (asr, 1,371), free solvent "
        "removed (fsr, 1,191) or their ions (ion, 100), and 1,826 which are not "
        "computation-ready (ncr), the property variant, no energy; properties: "
        "pore diameters, surface areas, void fraction, predicted stabilities",
        "CC BY 4.0",
        files=("asr", "fsr", "ion", "ncr"),
        given_by="CoreMofVariant",
    ),
    "qm9": DatasetAlias(
        "materials-toolkits/qm9",
        "QM9, 133,885 organic molecules with at most 9 heavy atoms (C, N, O, F), "
        "not periodic: total energy (U0), HOMO-LUMO gap as band gap; properties: "
        "the other targets of QM9 and the atomization energies",
        "CC0",
    ),
    "zinc250k": DatasetAlias(
        "materials-toolkits/zinc250k",
        "ZINC250k, 249,427 drug-like organic molecules, not periodic, with one "
        "conformer generated with RDKit (not from the source), no energy; "
        "properties: logP, QED, SAS",
    ),
}


def available_datasets() -> list[str]:
    """Names of the published datasets.

    Examples:
        >>> available_datasets()[:3]
        ['alex-mp-20', 'carbon-24', 'core-mof']
    """
    return sorted(DATASETS)


def resolve(name: str) -> tuple[str, str]:
    """Get the repository and the file of a dataset.

    Args:
        name: Name of the dataset. Upper case and "_" are accepted for "-".

    Returns:
        Hugging Face dataset repository and name of the file in it.

    Raises:
        KeyError: If the dataset is unknown, or if the name is the one of a
            file it was published in, "mp-20/train": the error writes the
            pipeline which gives it back.

    Examples:
        >>> resolve("mp-20")
        ('materials-toolkits/mp-20', 'all.hdf5')
    """
    name, _, file = name.partition("/")

    key = name.lower().replace("_", "-")
    if key not in DATASETS:
        raise KeyError(f'unknown dataset "{name}", must be one of {sorted(DATASETS)}')

    alias = DATASETS[key]
    if file in alias.files:
        raise KeyError(
            f'{key} is published as one file: "{file}" is given by the pipeline '
            f'{alias.pipeline(file)}.select("{key}"), see torchms.data.selection '
            "and the page of the dataset"
        )
    if file not in ("", "all"):
        raise KeyError(f'{key} is published as one file, it has no "{file}"')

    return alias.repo_id, alias.FILE


def dataset_url(name: str, revision: str = "main") -> str:
    """URL of the file of a dataset.

    Examples:
        >>> dataset_url("oqmd")
        'https://huggingface.co/datasets/materials-toolkits/oqmd/resolve/main/all.hdf5'
    """
    repo_id, filename = resolve(name)
    return f"{HUB_URL}/{repo_id}/resolve/{revision}/{filename}"


def load_dataset(
    name: str,
    transform: Callable[[Structures], Structures] | None = None,
    **kwargs: Any,
) -> HDF5Dataset:
    """Load a published dataset by its name, downloaded on the first call.

    Not needed to train or to select: auto_loader("mp-20", ...) and
    pipeline.select("mp-20") take the name. load_dataset is there to look at
    a dataset (len(dataset), dataset[:4]) and to choose yourself what is
    otherwise chosen for you: a revision or a token, a transform, your own
    DataLoader. The dataset it gives is then given to auto_loader or
    Node.select, which take it as it is.

    Every structure of the dataset: the published split of mp-20, the
    structures of lematerial without their duplicates or a variant of core-mof
    are given by a pipeline, see torchms.data.datasets.

    Requires huggingface_hub (pip install torchms[hub]).

    Args:
        name: Name of the dataset, see available_datasets.
        transform: Optional transform to apply to structures.
        **kwargs: Forwarded to huggingface_hub.hf_hub_download (revision,
            token, cache_dir, ...).

    Raises:
        KeyError: If the dataset is unknown, see resolve.
    """
    repo_id, filename = resolve(name)
    return HDF5Dataset.from_hub(repo_id, filename, transform=transform, **kwargs)
