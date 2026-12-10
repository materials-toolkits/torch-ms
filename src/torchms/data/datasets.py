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
| oqmd | unique: Unique |
| lematerial | unique: Unique |
| qmof | |
| core-mof | asr, fsr: CoreMofVariant |
| core-mof-2024 | asr, fsr, ion, ncr: CoreMofVariant |
| qm9 | |
| zinc250k | |

The first eight are inorganic crystals, qmof, core-mof and core-mof-2024 hold
metal-organic frameworks, qm9 and zinc250k organic molecules, which are not
periodic. They all have the same format and can be loaded together, see
auto_loader.

The name is all a dataset needs: load_dataset("mp-20") opens it, downloaded
on the first call, and auto_loader("mp-20", batch_size=128) gives its batches.

What a dataset was published in, several files, is a property of its
structures: the part of each structure of mp-20 (train, val, test), whether a
structure of lematerial is kept without its duplicates, the variant of a
structure of core-mof. A pipeline gives each one back:

```python
from torchms.data.loader import Output, StandardSplit

split = StandardSplit(Output("train"), Output("val"), Output("test"))
outputs = load_dataset("mp-20", select=split)
train = auto_loader(outputs["train"], batch_size=128, shuffle=True)
val = auto_loader(outputs["val"], batch_size=512)
```
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, overload

from torch.utils.data import Dataset as TorchDataset

from torchms.data.hdf5 import HDF5Dataset
from torchms.data.memory import InMemoryDataset

if TYPE_CHECKING:
    from torchms.data.loader.node import Node
    from torchms.data.loader.outputs import Outputs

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
        given_by: The node of torchms.data.loader which gives them back,
            reading the property: "StandardSplit", "Unique" or
            "CoreMofVariant". Empty for a dataset published in one file.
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
            'CoreMofVariant(Output("fsr"), "fsr")'
            >>> DATASETS["mp-20"].pipeline("val")
            'StandardSplit(Output("train"), Output("val"), Output("test"))'
        """
        if self.given_by == "StandardSplit":
            outputs = ", ".join(f'Output("{name}")' for name in self.files)
            return f"StandardSplit({outputs})"

        if self.given_by == "Unique":
            return f'Unique(Output("{file}"))'

        return f'{self.given_by}(Output("{file}"), "{file}")'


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
            f'{key} is published as one file: "{file}" is given by a pipeline, '
            f'load_dataset("{key}", select={alias.pipeline(file)})["{file}"], '
            "see torchms.data.loader and the page of the dataset"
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


# a published dataset by its name, or the path of an HDF5 file
DatasetPath = str | os.PathLike

# several of them, one dataset of their structures one after the other
DatasetPaths = Sequence[DatasetPath]

# what auto_loader is given: one of them, several, or a dataset
DatasetLike = DatasetPath | DatasetPaths | HDF5Dataset | InMemoryDataset


@overload
def load_dataset(
    source: DatasetPath | DatasetPaths,
    *,
    select: None = None,
    cache: str | os.PathLike | bool = True,
    **hub: Any,
) -> HDF5Dataset: ...


@overload
def load_dataset(
    source: DatasetPath | DatasetPaths,
    *,
    select: Node | str | os.PathLike,
    cache: str | os.PathLike | bool = True,
    **hub: Any,
) -> Outputs: ...


def load_dataset(
    source: DatasetPath | DatasetPaths,
    *,
    select: Node | str | os.PathLike | None = None,
    cache: str | os.PathLike | bool = True,
    **hub: Any,
) -> HDF5Dataset | Outputs:
    """A dataset, published or in a file, and the outputs of a pipeline on it.

    A published dataset is downloaded on the first call. Without pipeline,
    the dataset itself, every structure of it: to look at it (len(dataset),
    dataset[:4]) or to give it to auto_loader or a DataLoader of your own.
    With one, its outputs, each one a dataset: the published split of mp-20,
    the structures of lematerial without their duplicates or a variant of
    core-mof are given by a pipeline, see the table of the module.

    load_dataset(source, select=pipeline) is load_dataset(source).select(
    pipeline), see HDF5Dataset.select. A dataset in memory is selected the
    same way, dataset.select(pipeline).

    Requires huggingface_hub for a published dataset (pip install
    torchms[hub]).

    Several datasets, load_dataset(["lematerial", "mp-20"]), are one dataset of
    their structures one after the other, read from their files (see
    HDF5Dataset.concat): one pipeline selects from all of them, BySource
    tells them apart, and Structures.source is the position of the dataset
    of each structure, named by dataset.sources.

    Args:
        source: Name of a published dataset ("mp-20", see
            available_datasets) or path of an HDF5 file, or a list of them.
        select: A pipeline of selections (torchms.data.loader), or the path
            of its YAML file.
        cache: The JSON file of the selections, see HDF5Dataset.select.
        **hub: Forwarded to huggingface_hub.hf_hub_download for a published
            dataset (revision, token, cache_dir, ...).

    Returns:
        The dataset without pipeline, the dataset of each Output by its name
        with one, outputs["train"].

    Raises:
        KeyError: If the source is neither a file nor a published dataset.
        TypeError: If arguments of Hugging Face are given with a file or with
            several datasets.

    Examples:
        >>> import tempfile
        >>> from torchms.data.batching import Structures
        >>> from torchms.data.loader import Output, Split
        >>> split = Split(Output("train"), Output("val"), ratios=(0.8, 0.2))
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     file = os.path.join(directory, "structures.hdf5")
        ...     HDF5Dataset.from_structures(file, [Structures.water()] * 10)
        ...     len(load_dataset(file)), len(load_dataset(file, select=split)["val"])
        (10, 2)

        Two files, one dataset:

        >>> with tempfile.TemporaryDirectory() as directory:
        ...     a, b = (os.path.join(directory, f"{n}.hdf5") for n in "ab")
        ...     HDF5Dataset.from_structures(a, [Structures.water()] * 10)
        ...     HDF5Dataset.from_structures(b, [Structures.diamond()] * 5)
        ...     both = load_dataset([a, b])
        ...     len(both), [os.path.basename(name) for name in both.sources]
        (15, ['a.hdf5', 'b.hdf5'])
    """
    dataset = resolve_source(source, **hub)
    assert isinstance(dataset, HDF5Dataset)
    if select is None:
        return dataset

    return dataset.select(select, cache)


def resolve_source(source: DatasetLike, **hub: Any) -> HDF5Dataset | InMemoryDataset:
    """Dataset of a source: a published dataset, a file or a dataset.

    Args:
        source: Name of a published dataset ("mp-20"), path of an HDF5 file,
            a list of them, one dataset whose sources are named by them (see
            HDF5Dataset.concat), or a dataset without transform.
        **hub: Forwarded to huggingface_hub.hf_hub_download for a published
            dataset (revision, token, cache_dir, ...).

    Returns:
        The dataset of the source. A published dataset is downloaded on the
        first call.

    Raises:
        KeyError: If the source is neither a file nor a published dataset.
        ValueError: If the dataset has a transform.
        TypeError: If the source is a dataset which reads files at each read
            (CifDataset, VaspDataset), or if arguments of Hugging Face are
            given with a file, a dataset or several datasets.
    """
    if isinstance(source, (list, tuple)):
        if len(hub) > 0:
            raise TypeError(
                f"unexpected arguments {sorted(hub)} with several datasets: open "
                'each one, HDF5Dataset.from_hub(..., revision="...") or '
                "load_dataset(name, revision=...), then join them with "
                "HDF5Dataset.concat([...], names=[...])"
            )
        if len(source) == 0:
            raise ValueError("there must be at least one dataset in the list")

        parts = []
        for given in source:
            if not isinstance(given, (str, os.PathLike)):
                raise TypeError(
                    "a list of datasets holds names or paths of files, not "
                    f"{type(given).__name__}: join datasets with HDF5Dataset.concat"
                )
            part = resolve_source(given)
            assert isinstance(part, HDF5Dataset)
            parts.append(part)

        return HDF5Dataset.concat(parts, [os.fspath(given) for given in source])

    if isinstance(source, TorchDataset) and not isinstance(
        source, (HDF5Dataset, InMemoryDataset)
    ):
        raise TypeError(
            f"a {type(source).__name__} parses its files at each read: write it "
            'to an HDF5 file once, HDF5Dataset.from_structures("mine.hdf5", '
            'dataset), then load_dataset("mine.hdf5"), see "Your own structures" '
            "in the guide"
        )

    if isinstance(source, (HDF5Dataset, InMemoryDataset)):
        if len(hub) > 0:
            raise TypeError(
                f"unexpected arguments {sorted(hub)}: the other arguments are "
                "given to Hugging Face, for a published dataset given by its name"
            )
        if source.transform is not None:
            raise ValueError(
                "the dataset has a transform: give it to auto_loader instead, as "
                "augment or transform, which runs it where it is fastest"
            )

        return source

    if os.path.isfile(source):
        if len(hub) > 0:
            raise TypeError(
                f"unexpected arguments {sorted(hub)}: the other arguments are "
                "given to Hugging Face, for a published dataset given by its name"
            )

        return HDF5Dataset(source)

    repo_id, filename = resolve(os.fspath(source))
    # a transform is given to the dataset after, dataset.with_transform
    return HDF5Dataset.from_hub(repo_id, filename, transform=None, **hub)
