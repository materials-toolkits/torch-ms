"""What auto_loader is given: sources, each with its pipeline, and sets of loaders.

A source is a dataset, a published name, a file or a dataset object, with the
pipeline of selections it goes through. A set is a loader: the parts of sources
it is made of, and its own batch size, transform and augmentations. A part is
named "<source>/<output>", a source and a selection of its pipeline; a source
without pipeline is named alone. See auto_loader.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from torchms.data.datasets import DatasetLike, resolve_source
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.loader.config import (
    LoaderConfig,
    Storage,
    Transform,
    auto_config,
    dataset_size,
)
from torchms.data.loader.hardware import Hardware
from torchms.data.loader.node import Node
from torchms.data.loader.selections import Dataset
from torchms.data.memory import Epoch, InMemoryDataset

# between the name of a source and the name of a selection of its pipeline
SEPARATOR = "/"


@dataclass(frozen=True)
class Part:
    """A part of a source given to a set: its dataset and its rows.

    Attributes:
        key: Its name, "<source>/<output>" or "<source>".
        dataset: The part, a subset of the dataset of the source.
        rows: Its rows in the dataset of the source, to find a structure given
            to two sets.
    """

    key: str
    dataset: Dataset
    rows: torch.Tensor


@dataclass(frozen=True)
class Source:
    """A dataset and the pipeline it goes through, named in the parts of sets.

    Attributes:
        dataset: Name of a published dataset ("mp-20"), path of an HDF5 file,
            or a dataset without transform.
        pipeline: The pipeline of selections, or the path of its YAML file
            (see Node.save). None for every structure of the dataset.
        name: The name of the source in the parts, "<name>/<output>". By
            default the name of a published dataset, or the stem of a file;
            a dataset object is named.
        revision: Revision of a published dataset on Hugging Face.

    Examples:
        >>> Source("mp-20").key(), Source("data/my_mofs.hdf5").key()
        ('mp-20', 'my_mofs')
    """

    dataset: DatasetLike
    pipeline: Node | str | os.PathLike | None = None
    name: str | None = None
    revision: str | None = None

    def key(self) -> str:
        """The name of the source in the parts of sets.

        Raises:
            ValueError: If a dataset object is not named, or if the name has
                a "/".
        """
        name = self.name
        if name is None:
            if isinstance(self.dataset, (HDF5Dataset, InMemoryDataset)):
                raise ValueError(
                    "a dataset object has no name: name it, "
                    "Source(dataset, pipeline, name=...)"
                )
            path = Path(self.dataset)
            # a published name is given as it is, a path has a folder or a suffix
            is_path = isinstance(self.dataset, os.PathLike) or path.is_file()
            is_path = is_path or path.name != str(path) or path.suffix != ""
            name = path.stem if is_path else str(path)

        if SEPARATOR in name:
            raise ValueError(
                f'the name of a source has no "{SEPARATOR}": "{name}", it '
                "separates a source from a selection of its pipeline: name it, "
                "Source(..., name=...)"
            )

        return name

    def node(self) -> Node | None:
        """The pipeline, read from its file if it is a path."""
        if self.pipeline is None or isinstance(self.pipeline, Node):
            return self.pipeline

        return Node.load(self.pipeline)

    def parts(self, outputs: Sequence[str | None]) -> dict[str | None, Part]:
        """The parts of the source, its dataset resolved and selected once.

        Args:
            outputs: The selections of its pipeline asked for, None for the
                whole dataset of a source without pipeline.

        Raises:
            KeyError: If the pipeline has no selection of a name.
            ValueError: If a source without pipeline is asked a selection, or
                a source with a pipeline its whole dataset.
        """
        name = self.key()
        hub = {} if self.revision is None else {"revision": self.revision}
        dataset = resolve_source(self.dataset, **hub)
        node = self.node()

        if node is None:
            for output in outputs:
                if output is not None:
                    raise ValueError(
                        f'"{name}{SEPARATOR}{output}": the source "{name}" has no '
                        f'pipeline, it is named alone, "{name}"'
                    )
            rows = torch.arange(len(dataset), dtype=torch.int64)
            return {None: Part(name, dataset, rows)}

        selections = node.select(dataset)
        found = {}
        for output in outputs:
            if output is None:
                raise ValueError(
                    f'"{name}" has a pipeline: name one of its selections, '
                    f"{[f'{name}{SEPARATOR}{other}' for other in selections.names()]}"
                )
            if output not in selections:
                raise KeyError(
                    f'"{name}{SEPARATOR}{output}": the pipeline of "{name}" has no '
                    f'selection "{output}", must be one of {selections.names()}'
                )
            rows = selections[output]
            found[output] = Part(
                f"{name}{SEPARATOR}{output}", dataset.subset(rows), rows
            )

        return found

    @staticmethod
    def listed(sources: Any) -> dict[str, Source]:
        """The sources given to auto_loader, by name.

        Args:
            sources: A published name or a path, a Source, or a list of them.

        Raises:
            TypeError: If a dataset object is given without Source.
            ValueError: If there is no source, or two have the same name.

        Examples:
            >>> list(Source.listed(["mp-20", Source("qm9")]))
            ['mp-20', 'qm9']
        """
        if isinstance(sources, (str, os.PathLike, Source)):
            sources = [sources]

        if isinstance(sources, (HDF5Dataset, InMemoryDataset)) or not isinstance(
            sources, Sequence
        ):
            raise TypeError(
                f"a source is a published name, a path or a Source, not "
                f"{type(sources).__name__}: give a dataset object as "
                "Source(dataset, name=...)"
            )

        if len(sources) == 0:
            raise ValueError("there must be at least one source")

        found: dict[str, Source] = {}
        for source in sources:
            if isinstance(source, (str, os.PathLike)):
                source = Source(source)
            if not isinstance(source, Source):
                raise TypeError(
                    f"a source is a published name, a path or a Source, not "
                    f"{type(source).__name__}: give a dataset object as "
                    "Source(dataset, name=...)"
                )
            key = source.key()
            if key in found:
                raise ValueError(
                    f'two sources are named "{key}": name them, Source(..., name=...)'
                )
            found[key] = source

        return found


@dataclass(frozen=True)
class LoaderSet:  # pylint: disable=too-many-instance-attributes
    """A loader of auto_loader: the parts it is made of, and how it gives them.

    The parts are named "<source>/<output>", or "<source>" for a source without
    pipeline. At most one of ratio and parts is given; without them, the set
    takes every source whole, which have no pipeline.

    Attributes:
        batch_size: Number of structures of the batches given.
        ratio: The parts mixed in fixed shares in every batch: fractions
            summing to 1, or numbers of structures summing to batch_size.
        parts: The parts put one after the other, each structure given once
            per epoch.
        transform: Transform building the graphs (torchms.graph.transforms),
            run where it is fastest: on the GPU if there is one, on large
            batches which are then split.
        augment: Augmentations (torchms.data.augmentation), run before the
            transform.
        shuffle: If True, the structures are drawn in a random order at each
            epoch.
        drop_last: If True, a last batch smaller than batch_size is not given.
        epoch: When an epoch of a ratio ends. "shortest": when a part cannot
            fill its share of a batch any more, no structure is given twice.
            "longest": when every structure of every part has been given, the
            smaller parts are gone through several times.
        generator: Random number generator of the order of the structures.
        config: Configuration of the loader, instead of detecting one: the one
            of another loader, modified with dataclasses.replace, for
            instance. Its storage is where the parts of the set live.

    Examples:
        >>> LoaderSet(100, ratio={"a/train": 0.33, "b/train": 0.33, "c": 0.34}).counts()
        (33, 33, 34)
        >>> LoaderSet(128, ratio={"a/train": 96, "b": 32}).counts()
        (96, 32)
    """

    batch_size: int
    ratio: Mapping[str, float | int] | None = None
    parts: Sequence[str] | None = None
    transform: Transform | None = None
    augment: Transform | None = None
    shuffle: bool = False
    drop_last: bool = False
    epoch: Epoch = "shortest"
    generator: torch.Generator | None = None
    config: LoaderConfig | None = None

    def __post_init__(self):
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")

        if self.ratio is not None and self.parts is not None:
            raise ValueError(
                "a set gives its parts as ratio, shares in every batch, or as "
                "parts, one after the other: not both"
            )

        if self.ratio is None and self.parts is None:
            return

        keys = tuple(self.ratio if self.ratio is not None else self.parts or ())
        if len(keys) == 0:
            raise ValueError("a set must have at least one part")
        if len(set(keys)) != len(keys):
            raise ValueError(f"a part is given twice: {list(keys)}")

    def keys(self, sources: Mapping[str, Source]) -> tuple[str, ...]:
        """The names of the parts of the set, in their order.

        Args:
            sources: The sources, by name: a set without ratio and parts
                takes each of them whole.

        Raises:
            ValueError: If a set without ratio and parts is given a source
                with a pipeline.
        """
        if self.ratio is not None:
            return tuple(self.ratio)
        if self.parts is not None:
            return tuple(self.parts)

        piped = [
            name for name, source in sources.items() if source.pipeline is not None
        ]
        if len(piped) > 0:
            raise ValueError(
                f"the sources {piped} have a pipeline: a set names the parts it "
                "takes, LoaderSet(..., parts=[...]) or ratio={...}, among "
                f"{LoaderSet.choices(sources)}"
            )

        return tuple(sources)

    @staticmethod
    def choices(sources: Mapping[str, Source]) -> list[str]:
        """The parts a set can take, without selecting the datasets."""
        found = []
        for name, source in sources.items():
            node = source.node()
            if node is None:
                found.append(name)
            else:
                found.extend(f"{name}{SEPARATOR}{output}" for output in node.routes())

        return found

    def counts(self) -> tuple[int, ...]:
        """Number of structures of each part of ratio in every batch.

        Fractions are shared out by largest remainder, so that they sum to
        batch_size.

        Raises:
            ValueError: If the set has no ratio, if the numbers do not sum to
                batch_size or the fractions to 1, or if a part has no
                structure in a batch.
        """
        if self.ratio is None:
            raise ValueError("the set has no ratio")

        keys, values = list(self.ratio), list(self.ratio.values())
        integers = all(
            isinstance(value, int) and not isinstance(value, bool) for value in values
        )

        if integers:
            counts = [int(value) for value in values]
            if sum(counts) != self.batch_size:
                raise ValueError(
                    f"the numbers of structures of the ratio, {counts}, must sum "
                    f"to the batch size, {self.batch_size}"
                )
        else:
            if min(values) < 0 or not math.isclose(sum(values), 1.0, abs_tol=1e-6):
                raise ValueError(
                    f"the fractions of the ratio, {values}, must be positive and "
                    "sum to 1"
                )
            shares = [value * self.batch_size for value in values]
            counts = [math.floor(share) for share in shares]
            # the structures left go to the largest remainders
            order = sorted(range(len(shares)), key=lambda i: counts[i] - shares[i])
            for index in order[: self.batch_size - sum(counts)]:
                counts[index] += 1

        for key, count in zip(keys, counts):
            if count < 1:
                raise ValueError(
                    f'"{key}" has no structure in a batch of {self.batch_size}: '
                    "give it a larger share"
                )

        return tuple(counts)

    @staticmethod
    def split_key(key: str) -> tuple[str, str | None]:
        """The source and the output of the name of a part.

        Examples:
            >>> LoaderSet.split_key("crystals/train"), LoaderSet.split_key("molecules")
            (('crystals', 'train'), ('molecules', None))
        """
        name, separator, output = key.partition(SEPARATOR)

        return name, (output if separator else None)

    @staticmethod
    def named(sets: Any) -> dict[str, LoaderSet]:
        """The sets given to auto_loader, by name.

        A single set is named "set", the sets of a list "set 0", "set 1"...

        Raises:
            TypeError: If sets is not a LoaderSet, a list or a dict of them.
            ValueError: If there is no set.
        """
        if isinstance(sets, LoaderSet):
            named = {"set": sets}
        elif isinstance(sets, Mapping):
            named = dict(sets)
        elif isinstance(sets, Sequence) and not isinstance(sets, str):
            named = {f"set {index}": loader for index, loader in enumerate(sets)}
        else:
            raise TypeError(
                f"sets are a LoaderSet, LoaderSet(128), or a list or a dict of "
                f"them, not {type(sets).__name__}"
            )

        for loader in named.values():
            if not isinstance(loader, LoaderSet):
                raise TypeError(
                    f"a set is a LoaderSet, LoaderSet(128), not {type(loader).__name__}"
                )

        if len(named) == 0:
            raise ValueError("there must be at least one set")

        return named

    @staticmethod
    def resolve(
        sources: Mapping[str, Source], sets: Mapping[str, LoaderSet]
    ) -> dict[str, list[Part]]:
        """The parts of each set, each source resolved and selected once.

        Raises:
            KeyError: If a part names an unknown source, or a selection its
                pipeline does not have.
            ValueError: If a structure is given to two sets.
        """
        keys = {set_name: loader.keys(sources) for set_name, loader in sets.items()}

        asked: dict[str, list[str | None]] = {name: [] for name in sources}
        for given in keys.values():
            for key in given:
                name, output = LoaderSet.split_key(key)
                if name not in sources:
                    raise KeyError(
                        f'"{key}": unknown source "{name}", must be one of '
                        f"{list(sources)}"
                    )
                if output not in asked[name]:
                    asked[name].append(output)

        found = {
            name: sources[name].parts(outputs)
            for name, outputs in asked.items()
            if len(outputs) > 0
        }

        parts = {
            set_name: [
                found[name][output] for name, output in map(LoaderSet.split_key, given)
            ]
            for set_name, given in keys.items()
        }
        LoaderSet.check_disjoint(parts)

        return parts

    @staticmethod
    def check_disjoint(parts: Mapping[str, Sequence[Part]]) -> None:
        """Refuse a structure of a source given to two sets.

        Raises:
            ValueError: If two sets have a structure of a source in common.
        """
        seen: dict[str, list[tuple[str, Part]]] = {}
        for set_name, given in parts.items():
            for part in given:
                source = LoaderSet.split_key(part.key)[0]
                for other_set, other in seen.get(source, []):
                    if other_set == set_name:
                        continue
                    common = int(torch.isin(part.rows, other.rows).sum())
                    if common > 0:
                        raise ValueError(
                            f'{common} structures of "{source}" are in the sets '
                            f'"{other_set}" ("{other.key}") and "{set_name}" '
                            f'("{part.key}"): a set which reuses structures on '
                            "purpose is made by another call of auto_loader"
                        )
                seen.setdefault(source, []).append((set_name, part))

    @staticmethod
    def storage(
        parts: Mapping[str, Sequence[Part]],
        sets: Mapping[str, LoaderSet],
        hardware: Hardware,
    ) -> Storage:
        """Where the parts of every set live together: GPU, RAM or file."""
        datasets = [part.dataset for given in parts.values() for part in given]
        size = sum(dataset_size(dataset) for dataset in datasets)
        n_structures = sum(len(dataset) for dataset in datasets)
        largest = max(loader.batch_size for loader in sets.values())

        return auto_config(n_structures, size, largest, hardware).storage
