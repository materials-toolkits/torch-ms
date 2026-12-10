"""auto_loader: a loader of datasets, fitted to the hardware.

A loader takes datasets: a published one by its name, a file, or the outputs
of a pipeline, which load_dataset(..., select=pipeline) and dataset.select
give (torchms.data.loader). Each call makes one loader.

```python
# one dataset, by its name or the path of its file
loader = auto_loader("mp-20", batch_size=128, transform=AddRadiusGraph(5.0))

# the outputs of a pipeline, a loader each
outputs = load_dataset("mp-20", select=split)  # outputs train, val, test
train = auto_loader(outputs["train"], batch_size=128, shuffle=True)
val = auto_loader(outputs["val"], batch_size=512)

# several datasets mixed in fixed shares in every batch
mixed = auto_loader(outputs["train"], "zinc250k", batch_size=128, shares=(0.5, 0.5))
```

Each call detects the hardware (torchms.data.loader.hardware) and chooses
where its datasets live, GPU, RAM or file (torchms.data.loader.config), from
what is free when it is called.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence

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
from torchms.data.memory import Epoch, InMemoryDataset, MixedDataset


def resolve_sources(
    sources: Sequence[HDF5Dataset | InMemoryDataset],
    batch_size: int,
    hardware: Hardware,
    storage: Storage | None = None,
    *,
    counts: Sequence[int] | None = None,
    epoch: Epoch = "shortest",
) -> InMemoryDataset:
    """One dataset in memory from several datasets.

    Args:
        sources: The datasets, from files or in memory.
        batch_size: Number of structures of the batches given.
        hardware: What the loader can use: the datasets are put on the GPU if
            they fit there, in RAM otherwise.
        storage: Where the datasets live, if it is already decided.
        counts: Number of structures of each dataset in a batch, see
            MixedDataset.of. Without it, the datasets are one after the other,
            each structure given once per epoch.
        epoch: When an epoch of datasets mixed with counts ends, see
            MixedDataset.of.

    Returns:
        The datasets together. Structures.source of a structure is the
        position of its source in the sources of the result: one per dataset,
        or several for a dataset of several sources, which counts as one
        dataset in the counts.

    Raises:
        ValueError: If there is no dataset, if the datasets do not fit
            together in memory, if there is not one count per dataset, or if
            the counts do not sum to batch_size.
    """
    if len(sources) == 0:
        raise ValueError("there must be at least one dataset")

    if counts is not None:
        if len(counts) != len(sources):
            raise ValueError("there must be one count per dataset")

        if sum(counts) != batch_size:
            raise ValueError(
                f"the counts {list(counts)} must sum to the batch size, {batch_size}"
            )

    if storage is None:
        n_structures = sum(len(dataset) for dataset in sources)
        size = sum(dataset_size(dataset) for dataset in sources)
        storage = auto_config(n_structures, size, batch_size, hardware).storage

    if storage == "file":
        raise ValueError(
            "several datasets are loaded together in memory, where these ones "
            "do not fit"
        )

    device = hardware.device if storage == "gpu" else torch.device("cpu")
    in_memory = []
    for dataset in sources:
        if isinstance(dataset, HDF5Dataset):
            moved = InMemoryDataset.from_hdf5(dataset, device)
        else:
            moved = dataset.to(device)

        # a dataset of several sources, the outputs of a pipeline on several
        # datasets, keeps them: one share, a source per dataset
        in_memory.append(moved)

    if counts is not None:
        return MixedDataset.of(in_memory, counts, epoch)

    return InMemoryDataset.concat(in_memory)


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

    @property
    def sources(self) -> tuple[str, ...]:
        """Names of the datasets the structures come from, by Structures.source.

        One per dataset given to auto_loader, in their order, and one per
        source of a dataset of several, load_dataset(["a", "b"]) or one of
        its outputs: the datasets mixed in a share are told apart.
        """
        return self.dataset.sources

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

    def __repr__(self) -> str:
        return (
            f"AutoLoader: {len(self)} batches of {self.batch_size} structures, "
            f"{self.length} structures by epoch\n{self.config}"
        )


def auto_loader(  # pylint: disable=too-many-arguments
    *datasets: DatasetLike,
    batch_size: int,
    shares: Sequence[float | int] | None = None,
    transform: Transform | None = None,
    augment: Transform | None = None,
    shuffle: bool = False,
    drop_last: bool = False,
    epoch: Epoch = "shortest",
    generator: torch.Generator | None = None,
    config: LoaderConfig | None = None,
    device: torch.device | str | None = None,
    probe: bool = True,
) -> AutoLoader:
    """A loader of datasets configured for the hardware at hand.

    Detects the CPU cores, the RAM and the GPU, chooses where the datasets
    live, the size of the batches the graphs are built on and the number of
    workers, and gives the batches on the device with their graphs.

    Args:
        *datasets: The datasets of the loader: a dataset, the name of a
            published one ("mp-20"), the path of an HDF5 file, or a list of
            names and paths, one dataset of their structures. Several are one
            after the other, each structure given once per epoch, or mixed in
            fixed shares in every batch with shares. An output of a pipeline
            on several datasets is one dataset, of one share.
        batch_size: Number of structures of the batches given.
        shares: The share of every batch of each dataset, in their order:
            fractions summing to 1, or numbers of structures summing to
            batch_size, see MixedDataset.counts. None for the datasets one
            after the other.
        transform: Transform building the graphs (torchms.graph.transforms),
            run where it is fastest: on the GPU if there is one, on large
            batches which are then split.
        augment: Augmentations (torchms.data.augmentation), run before the
            transform.
        shuffle: If True, the structures are drawn in a random order at each
            epoch.
        drop_last: If True, a last batch smaller than batch_size is not given.
        epoch: When an epoch of shares ends. "shortest": when a dataset cannot
            fill its share of a batch any more, no structure is given twice.
            "longest": when every structure of every dataset has been given,
            the smaller ones are gone through several times.
        generator: Random number generator of the order of the structures.
        config: Configuration of the loader, instead of detecting one: the one
            of another loader, modified with dataclasses.replace, for
            instance. Its storage is where the datasets live.
        device: Device of the batches, the GPU by default if there is one.
        probe: If True and there is a GPU, the size of the large batches is
            measured on a sample, in about a second. If False it comes from
            the size of the memory of the GPU.

    Returns:
        The loader, iterated once per epoch. print(loader) says what was
        chosen and why. Structures.source of a structure is the position of
        its dataset in loader.sources: a dataset given, or one of the
        datasets of a dataset of several.

    Raises:
        KeyError: If a name is neither a file nor a published dataset.
        TypeError: If a dataset parses files at each read, a CifDataset: it
            is written to an HDF5 file first.
        ValueError: If there is no dataset, if there is not one share per
            dataset or the shares are not valid, if a dataset has a transform,
            or if the datasets do not fit together in memory.

    Examples:
        >>> import os, tempfile
        >>> from torchms.data.batching import Structures
        >>> from torchms.graph.transforms import AddRadiusGraph
        >>> batch = Structures.collate([Structures.diamond(), Structures.zincblende()])
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     file = os.path.join(directory, "structures.hdf5")
        ...     HDF5Dataset.from_structures(file, [batch] * 5)
        ...     loader = auto_loader(
        ...         file, batch_size=4, transform=AddRadiusGraph(3.0), device="cpu"
        ...     )
        ...     len(loader), [len(s.graph.num_edges) for s in loader]
        (3, [4, 4, 2])
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if len(datasets) == 0:
        raise ValueError(
            "there must be at least one dataset: auto_loader(dataset, batch_size=...)"
        )

    counts = None
    if shares is not None:
        if len(shares) != len(datasets):
            raise ValueError(
                f"there must be one share per dataset: {len(shares)} shares, "
                f"{len(datasets)} datasets"
            )
        counts = MixedDataset.counts_of(shares, batch_size)

    resolved = [resolve_source(given) for given in datasets]
    hardware = detect_hardware(device)

    dataset: HDF5Dataset | InMemoryDataset
    if len(resolved) == 1 and counts is None:
        # one dataset: placed where its configuration says, see place
        dataset = resolved[0]
    else:
        dataset = resolve_sources(
            resolved,
            batch_size,
            hardware,
            None if config is None else config.storage,
            counts=counts,
            epoch=epoch,
        )

    if config is None:
        config = detect_config(
            dataset, batch_size, hardware, transform if probe else None
        )

    return AutoLoader(
        dataset,
        config,
        hardware,
        batch_size,
        transform=transform,
        augment=augment,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=generator,
    )
