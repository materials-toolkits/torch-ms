"""auto_loader: loaders of datasets, each with its pipeline, fitted to the hardware.

A source is a dataset, a published name, a file or a dataset object, with the
pipeline of selections it goes through (torchms.data.loader). A set is a
loader: the parts of sources it is made of, and its own batch size,
transform and augmentations. A part is named "<source>/<output>", a source and
a selection of its pipeline; a source without pipeline is named alone.

```python
# one dataset, by its name or the path of its file: one loader
loader = auto_loader("mp-20", LoaderSet(128, transform=AddRadiusGraph(5.0)))

# several datasets, and a loader per set
loaders = auto_loader(
    [Source("mp-20", split), Source("zinc250k")],   # outputs train, val, test
    {
        "train": LoaderSet(
            batch_size=128,
            ratio={"mp-20/train": 0.5, "zinc250k": 0.5},
            transform=AddRadiusGraph(5.0),
            shuffle=True,
        ),
        "val": LoaderSet(batch_size=512, parts=["mp-20/val"]),
    },
)
loaders["train"], loaders["val"]
```

The hardware is detected once (torchms.data.loader.hardware), where the
datasets live (GPU, RAM or file) is decided for all the sets together
(torchms.data.loader.config), and a structure given to two sets is an error.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, overload

import torch
from torch.utils.data import DataLoader, Sampler

from torchms.data.batching import Structures
from torchms.data.datasets import DatasetLike, resolve_source
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.loader.config import (
    LoaderConfig,
    Storage,
    Transform,
    auto_config,
    dataset_size,
    detect_config,
    place,
)
from torchms.data.loader.hardware import Hardware, detect_hardware
from torchms.data.loader.on_device import OnDevice
from torchms.data.loader.sources import LoaderSet, Part, Source
from torchms.data.memory import Epoch, InMemoryDataset, MixedDataset


def resolve_sources(
    sources: Sequence[DatasetLike],
    batch_size: int,
    hardware: Hardware,
    storage: Storage | None = None,
    *,
    names: Sequence[str],
    counts: Sequence[int] | None = None,
    epoch: Epoch = "shortest",
) -> InMemoryDataset:
    """One dataset in memory from several sources, see resolve_source.

    Args:
        sources: Published datasets ("mp-20"), files or datasets.
        batch_size: Number of structures of the batches given.
        hardware: What the loader can use: the dataset is put on the GPU if
            it fits there, in RAM otherwise.
        storage: Where the dataset lives, if it is already decided.
        counts: Number of structures of each source in a batch, see
            MixedDataset.of. Without it, the structures of the sources are one
            dataset, each one given once per epoch.
        epoch: When an epoch of sources mixed with counts ends, see
            MixedDataset.of.
        names: The name of each source, the name of its part, see LoaderSet.

    Returns:
        The dataset of the sources. Structures.source of a structure is the
        position of its source, and the dataset's sources their names.

    Raises:
        ValueError: If there is no source, if the datasets do not fit
            together in memory, if there is not one count or one name per
            source, if a dataset in memory has several sources, or if the
            counts do not sum to batch_size.
    """
    if len(sources) == 0:
        raise ValueError("there must be at least one source")

    if len(names) != len(sources):
        raise ValueError("there must be one name per source")

    if counts is not None:
        if len(counts) != len(sources):
            raise ValueError("there must be one count per source")

        if sum(counts) != batch_size:
            raise ValueError(
                f"the counts {list(counts)} must sum to the batch size, {batch_size}"
            )

    datasets = [resolve_source(source) for source in sources]

    if storage is None:
        n_structures = sum(len(dataset) for dataset in datasets)
        size = sum(dataset_size(dataset) for dataset in datasets)
        storage = auto_config(n_structures, size, batch_size, hardware).storage

    if storage == "file":
        raise ValueError(
            "several datasets are loaded together in memory, where these ones "
            "do not fit"
        )

    device = hardware.device if storage == "gpu" else torch.device("cpu")
    in_memory = []
    for name, dataset in zip(names, datasets):
        if isinstance(dataset, HDF5Dataset):
            moved = InMemoryDataset.from_hdf5(dataset, device)
        else:
            moved = dataset.to(device)

        if len(moved.sources) != 1:
            raise ValueError(
                f"the dataset of {name} has several sources, {list(moved.sources)}: "
                "a name is given to a dataset of one source"
            )
        in_memory.append(moved)

    if counts is not None:
        return MixedDataset.of(in_memory, counts, epoch, names=names)

    return InMemoryDataset.concat(in_memory, names=names)


class EpochOrder(Sampler[int]):
    """Order of the structures of an epoch of a dataset in memory, for a DataLoader.

    A DataLoader draws its own order. A dataset mixing several ones in fixed
    shares has an order of its own, see MixedDataset.order: its batches are
    cut in it.
    """

    def __init__(
        self,
        dataset: InMemoryDataset,
        shuffle: bool,
        generator: torch.Generator | None,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.generator = generator

    def __iter__(self) -> Iterator[int]:
        return iter(self.dataset.order(self.shuffle, self.generator).tolist())

    def __len__(self) -> int:
        return self.dataset.epoch_size()


def chain(*transforms: Transform | None) -> Transform | None:
    """One transform applying the ones given in order, None if there is none."""
    steps = [transform for transform in transforms if transform is not None]

    if len(steps) == 0:
        return None

    if len(steps) == 1:
        return steps[0]

    def apply(structures: Structures) -> Structures:
        for step in steps:
            structures = step(structures)

        return structures

    return apply


class AutoLoader:
    """Batches of a dataset, loaded as its configuration says.

    Made by auto_loader. It is iterated once per epoch.

    Attributes:
        config: How the dataset is loaded, and why.
        hardware: The hardware detected, with the device of the batches.
        batch_size: Number of structures of the batches given.
        dataset: The dataset the batches come from: an InMemoryDataset when it
            is in memory, an HDF5Dataset when it is read from its file.
    """

    def __init__(
        self,
        source: HDF5Dataset | InMemoryDataset,
        config: LoaderConfig,
        hardware: Hardware,
        batch_size: int,
        *,
        transform: Transform | None = None,
        augment: Transform | None = None,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ):
        if config.loader_batch_size % batch_size != 0:
            raise ValueError(
                f"the large batches of the config, {config.loader_batch_size} "
                f"structures, must be a multiple of the batch size, {batch_size}"
            )

        self.config = config
        self.hardware = hardware
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.generator = generator
        self.length = (
            source.epoch_size() if isinstance(source, InMemoryDataset) else len(source)
        )

        self.dataset: HDF5Dataset | InMemoryDataset
        self.loader: DataLoader | None = None
        self.transform = chain(augment, transform)

        if config.graphs_on == "workers":
            # everything runs in the workers of a DataLoader
            in_workers, self.transform = self.transform, None
        elif config.storage == "file":
            # augmentations are cheap in the workers, graphs are not
            in_workers, self.transform = augment, transform
        else:
            in_workers = None

        self.dataset = place(source, config, hardware.device).with_transform(in_workers)

        if config.storage == "file" or config.graphs_on == "workers":
            # datasets mixed in fixed shares are read in their own order
            sampler = None
            if isinstance(self.dataset, MixedDataset):
                sampler = EpochOrder(self.dataset, shuffle, generator)

            if config.num_workers > 0:
                Hardware.allow_open_files()

            self.loader = DataLoader(
                self.dataset,
                batch_size=config.loader_batch_size,
                shuffle=shuffle if sampler is None else None,
                sampler=sampler,
                num_workers=config.num_workers,
                persistent_workers=config.num_workers > 0,
                generator=generator,
            )

    def batches(self) -> Iterable[Structures]:
        """Batches of an epoch as they are read, before the device."""
        if self.loader is not None:
            return self.loader

        assert isinstance(self.dataset, InMemoryDataset)

        return self.dataset.batches(
            self.config.loader_batch_size, self.shuffle, generator=self.generator
        )

    def __iter__(self) -> Iterator[Structures]:
        size = None
        if self.config.loader_batch_size != self.batch_size:
            size = self.batch_size

        device = self.hardware.device
        for structures in OnDevice(self.batches(), device, self.transform, size):
            if self.drop_last and len(structures.num_atoms) < self.batch_size:
                continue

            yield structures

    def __len__(self) -> int:
        """Number of batches of an epoch."""
        if self.drop_last:
            return self.length // self.batch_size

        return math.ceil(self.length / self.batch_size)

    @classmethod
    def from_set(
        cls,
        loader_set: LoaderSet,
        parts: Sequence[Part],
        *,
        storage: Storage,
        hardware: Hardware,
        probe: bool = True,
    ) -> AutoLoader:
        """The loader of a set of auto_loader, from its parts.

        Args:
            loader_set: The set.
            parts: The parts of the set, in its order.
            storage: Where the datasets live, if the set has no config.
            hardware: What the loader can use.
            probe: If True, the size of the large batches is measured.
        """
        where = storage if loader_set.config is None else loader_set.config.storage

        dataset: Any
        if len(parts) == 1 and loader_set.ratio is None and where == "file":
            # one part read from its file
            dataset = parts[0].dataset
        else:
            dataset = resolve_sources(
                [part.dataset for part in parts],
                loader_set.batch_size,
                hardware,
                where,
                counts=None if loader_set.ratio is None else loader_set.counts(),
                epoch=loader_set.epoch,
                names=[part.key for part in parts],
            )

        config = loader_set.config
        if config is None:
            config = detect_config(
                dataset,
                loader_set.batch_size,
                hardware,
                loader_set.transform if probe else None,
            )

        return cls(
            dataset,
            config,
            hardware,
            loader_set.batch_size,
            transform=loader_set.transform,
            augment=loader_set.augment,
            shuffle=loader_set.shuffle,
            drop_last=loader_set.drop_last,
            generator=loader_set.generator,
        )


Sources = str | os.PathLike | Source | Sequence[str | os.PathLike | Source]


@overload
def auto_loader(
    sources: Sources,
    sets: LoaderSet,
    *,
    device: torch.device | str | None = None,
    probe: bool = True,
) -> AutoLoader: ...


@overload
def auto_loader(
    sources: Sources,
    sets: Mapping[str, LoaderSet],
    *,
    device: torch.device | str | None = None,
    probe: bool = True,
) -> dict[str, AutoLoader]: ...


@overload
def auto_loader(
    sources: Sources,
    sets: Sequence[LoaderSet],
    *,
    device: torch.device | str | None = None,
    probe: bool = True,
) -> list[AutoLoader]: ...


def auto_loader(
    sources: Sources,
    sets: LoaderSet | Sequence[LoaderSet] | Mapping[str, LoaderSet],
    *,
    device: torch.device | str | None = None,
    probe: bool = True,
) -> AutoLoader | list[AutoLoader] | dict[str, AutoLoader]:
    """Loaders of datasets configured for the hardware at hand.

    Detects the CPU cores, the RAM and the GPU, chooses where the datasets
    live, the size of the batches the graphs are built on and the number of
    workers, and gives the batches on the device with their graphs.

    Args:
        sources: One dataset, by the name of a published dataset ("mp-20") or
            the path of an HDF5 file. Or a Source, a dataset with the
            pipeline of selections it goes through, or a dataset object
            named, Source(dataset, name="mine"). Or a list of them, for
            several datasets.
        sets: The loaders to make: a LoaderSet, a list or a dict of them,
            each with the parts of sources it takes ("mp-20/train"), in fixed
            shares in every batch or one after the other, and its own batch
            size, transform and augmentations.
        device: Device of the batches, the GPU by default if there is one.
        probe: If True and there is a GPU, the size of the large batches is
            measured on a sample, in about a second. If False it comes from
            the size of the memory of the GPU.

    Returns:
        The loaders in the shape of sets: a loader for a LoaderSet, a list in
        the order of a list, a dict by the names of a dict. A loader is
        iterated once per epoch; its config says what was chosen and why.

    Raises:
        KeyError: If a source is neither a file nor a published dataset, or
            a part names an unknown source or selection.
        TypeError: If a dataset object is given without Source, or sets are
            not LoaderSets.
        ValueError: If a dataset has a transform, if two sources have the
            same name, if a structure is given to two sets, or if the
            datasets of a set do not fit together in memory.

    Examples:
        >>> import tempfile
        >>> from torchms.data.batching import Structures
        >>> from torchms.graph.transforms import AddRadiusGraph
        >>> batch = Structures.collate([Structures.diamond(), Structures.zincblende()])
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     file = os.path.join(directory, "structures.hdf5")
        ...     HDF5Dataset.from_structures(file, [batch] * 5)
        ...     loader = auto_loader(
        ...         file, LoaderSet(4, transform=AddRadiusGraph(3.0)), device="cpu"
        ...     )
        ...     len(loader), [len(s.graph.num_edges) for s in loader]
        (3, [4, 4, 2])
    """
    listed = Source.listed(sources)
    named = LoaderSet.named(sets)
    hardware = detect_hardware(device)

    parts = LoaderSet.resolve(listed, named)
    storage = LoaderSet.storage(parts, named, hardware)
    loaders = {
        set_name: AutoLoader.from_set(
            loader, parts[set_name], storage=storage, hardware=hardware, probe=probe
        )
        for set_name, loader in named.items()
    }

    if isinstance(sets, LoaderSet):
        return loaders["set"]
    if isinstance(sets, Mapping):
        return loaders

    return list(loaders.values())
