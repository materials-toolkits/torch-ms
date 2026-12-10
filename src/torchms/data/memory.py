"""Dataset of structures held in memory, on the CPU or on a GPU."""

import copy
import dataclasses
import math
import os
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .batching import Structures
from .hdf5 import PROPERTIES_GROUP, HDF5Dataset, Indices

if TYPE_CHECKING:
    from .loader.node import Node
    from .loader.outputs import Outputs

# when an epoch of datasets mixed in fixed shares ends
Epoch = Literal["shortest", "longest"]


class InMemoryDataset(Dataset):
    """Structures held in memory as one batch, on the CPU or on a GPU.

    A batch is a selection of tensors already in memory: nothing is read from
    a file, and no worker is needed. On a GPU the batches are built there, and
    the transform runs there too.

    The datasets of crystals published are small enough: LeMat-Bulk, the
    largest one, is 1.6 GB for 5 million structures.

    A DataLoader batches it without sampler nor collate function, with
    num_workers=0. batches gives the same batches without the DataLoader,
    which is faster for large batches.

    Args:
        structures: All the structures of the dataset, as one batch without
            graph. They are used as they are, on their device.
        transform: Optional transform applied to each batch of structures.
        sources: Name of each dataset the structures come from, by the value
            of Structures.source. Their position by default, "0" for a
            dataset alone. Given by concat and from_hdf5: the file of a
            dataset read from one.

    Examples:
        >>> structures = [Structures.diamond(), Structures.zincblende()] * 2
        >>> batch = Structures.collate(structures)
        >>> dataset = InMemoryDataset(batch)
        >>> len(dataset), dataset[[3, 0]].num_atoms
        (4, tensor([8, 8]))
        >>> [len(structures.num_atoms) for structures in dataset.batches(3)]
        [3, 1]
    """

    def __init__(
        self,
        structures: Structures,
        transform: Callable[[Structures], Structures] | None = None,
        sources: Sequence[str] | None = None,
    ):
        if structures.without_graphs() is not structures:
            raise ValueError("the structures of a dataset have no graph")

        # an empty dataset, which a selection can leave, is one source too
        num_sources = int(structures.source.max()) + 1 if len(structures.source) else 1
        if sources is None:
            sources = [str(source) for source in range(num_sources)]

        if len(sources) < num_sources:
            raise ValueError(
                f"the structures come from {num_sources} datasets, which must "
                f"have a name each: {list(sources)}"
            )

        self.structures = structures
        self.transform = transform
        self.sources = tuple(sources)

    @classmethod
    def from_hdf5(
        cls,
        hdf5_file: str | os.PathLike | HDF5Dataset,
        device: torch.device | str = "cpu",
        transform: Callable[[Structures], Structures] | None = None,
    ) -> "InMemoryDataset":
        """Read a whole HDF5 file in memory.

        Args:
            hdf5_file: Path of the HDF5 file, or the dataset of this file. Of
                a subset of a file, its structures only are read.
            device: Device of the structures, "cuda" for instance.
            transform: Optional transform applied to each batch of structures.

        Returns:
            The dataset, whose sources are the ones of the dataset of the file:
            named after the path of the file by default. A dataset of several
            files keeps the source of each structure.
        """
        if isinstance(hdf5_file, HDF5Dataset):
            dataset = hdf5_file.with_transform(None)
        else:
            dataset = HDF5Dataset(hdf5_file)

        sources = list(dataset.sources)

        if len(dataset.files) > 1:
            rows = (
                np.arange(len(dataset)) if dataset.indices is None else dataset.indices
            )
            if len(rows) == 0 or not bool((rows[1:] > rows[:-1]).all()):
                # no structure, or the files are not read one after the other
                return cls(dataset[:].to(device), transform, sources)

            # each file read whole, or its rows, then the files together
            parts = {
                int(file): cls.from_hdf5(part.subset(local), device)
                for file, (part, local) in zip(
                    np.unique(np.searchsorted(dataset.file_ptr, rows, "right") - 1),
                    dataset.split_by_file(rows),
                )
            }
            moved = [
                dataclasses.replace(
                    part.structures,
                    source=torch.full_like(part.structures.source, file),
                )
                for file, part in parts.items()
            ]
            return cls(Structures.collate(moved), transform, sources)

        if dataset.indices is not None:
            # some of the structures of the file only
            return cls(dataset[:].to(device), transform, sources)

        # each array of the file is read whole, which is much faster than
        # reading the structures by their indices
        def read(name: str) -> torch.Tensor:
            return torch.from_numpy(dataset.dataset(name)[...])

        num_atoms = read("num_atoms")
        ptr = F.pad(torch.cumsum(num_atoms, dim=0), (1, 0), value=0)

        if not torch.equal(read("ptr"), ptr[:-1]):
            # atoms which are not stored in the order of the structures
            return cls(dataset[:].to(device), transform, sources)

        structures = Structures(
            lattice=read("lattice"),
            x=read("x"),
            z=read("z"),
            num_atoms=num_atoms,
            ptr=ptr,
            total_energy=read("total_energy"),
            energy_above_hull=read("energy_above_hull"),
            band_gap=read("band_gap"),
            formation_energy_per_atom=read("formation_energy_per_atom"),
            pbc=read("pbc") if dataset.has_pbc() else None,
            properties={
                name: read(f"{PROPERTIES_GROUP}/{name}")
                for name in dataset.property_names()
            },
        )

        return cls(structures.to(device), transform, sources)

    @classmethod
    def concat(
        cls,
        datasets: Sequence["InMemoryDataset"],
        names: Sequence[str] | None = None,
        transform: Callable[[Structures], Structures] | None = None,
    ) -> "InMemoryDataset":
        """One dataset with the structures of several, one after the other.

        What auto_loader builds a loader of several datasets with.

        The datasets can hold crystals, molecules, or both: shuffled batches
        of the result mix them. It has every property of the datasets, NaN for
        the structures of a dataset without this property.

        Each structure keeps where it comes from: Structures.source is the
        position of its dataset, and sources their names. The sources of a
        dataset already combined are kept, after the ones of the datasets
        before it.

        Args:
            datasets: Datasets on the same device. Their transforms are not
                kept.
            names: Names of the sources of the result, one per source of the
                datasets, in their order. The sources of the datasets by
                default.
            transform: Optional transform applied to each batch of structures.

        Raises:
            ValueError: If there is no dataset, or not one name per source.

        Examples:
            >>> crystals = InMemoryDataset(Structures.collate([Structures.diamond()] * 3))
            >>> molecules = InMemoryDataset(Structures.collate([Structures.water()] * 2))
            >>> dataset = InMemoryDataset.concat([crystals, molecules])
            >>> len(dataset), dataset[[4, 0]].pbc.all(dim=1)
            (5, tensor([False,  True]))
            >>> dataset.structures.source, dataset.sources
            (tensor([0, 0, 0, 1, 1]), ('0', '0'))
            >>> InMemoryDataset.concat([crystals, molecules], ["c", "m"]).sources
            ('c', 'm')
        """
        if len(datasets) == 0:
            raise ValueError("there must be at least one dataset")

        parts = []
        offset = 0
        for dataset in datasets:
            # the sources of each dataset after the ones of the datasets before
            source = dataset.structures.source + offset
            parts.append(dataclasses.replace(dataset.structures, source=source))
            offset += len(dataset.sources)

        structures = Structures.collate(parts)
        sources = [name for dataset in datasets for name in dataset.sources]

        if names is not None:
            if len(names) != len(sources):
                raise ValueError(
                    f"the datasets have {len(sources)} sources, which must have "
                    f"a name each: {list(names)}"
                )
            sources = list(names)

        return cls(structures, transform, sources)

    def device(self) -> torch.device:
        """Device of the structures, and of the batches."""
        return self.structures.device()

    def to(self, device: torch.device | str) -> "InMemoryDataset":
        """The dataset with its structures on a device."""
        moved = copy.copy(self)
        moved.structures = self.structures.to(device)

        return moved

    def with_transform(
        self, transform: Callable[[Structures], Structures] | None
    ) -> "InMemoryDataset":
        """The same dataset, sharing its structures, with another transform."""
        other = copy.copy(self)
        other.transform = transform

        return other

    def select(
        self,
        pipeline: "Node | str | os.PathLike",
        cache: str | os.PathLike | bool = True,
    ) -> "Outputs":
        """The outputs of a pipeline of selections, each one a dataset.

        load_dataset(name, select=pipeline) does the same from a name or a
        path. The selections are computed once, then kept in a JSON file:
        a dataset in
        memory has no file of its own, its selections are kept only in a file
        given as cache.

        Args:
            pipeline: The pipeline (torchms.data.loader), or the path of its
                YAML file (Node.save).
            cache: The JSON file of the selections. True for the default
                file, see Selections.default_file, False to compute them at
                each call.

        Returns:
            The dataset of each Output of the pipeline, by its name,
            outputs["train"]: a subset of this dataset, given to auto_loader
            as it is.

        Examples:
            >>> from torchms.data.loader import Output, Split
            >>> dataset = InMemoryDataset(Structures.collate([Structures.water()] * 10))
            >>> split = Split(Output("train"), Output("val"), ratios=(0.8, 0.2))
            >>> outputs = dataset.select(split, cache=False)
            >>> len(outputs["train"]), len(outputs["val"])
            (8, 2)
        """
        # the loader is built on the datasets, it is imported when it is used
        from torchms.data.loader.outputs import (  # pylint: disable=import-outside-toplevel
            Outputs,
        )

        return Outputs.of(self, pipeline, cache)

    def subset(self, indices: Indices) -> "InMemoryDataset":
        """Dataset of some of the structures, copied.

        Args:
            indices: Indices of the structures kept, in the order they will
                have, shape (n,).

        Returns:
            A dataset of these structures on the same device, with the same
            transform.

        Examples:
            >>> structures = [Structures.diamond(), Structures.water()] * 2
            >>> dataset = InMemoryDataset(Structures.collate(structures))
            >>> dataset.subset([3, 0]).structures.num_atoms
            tensor([3, 8])
        """
        index = torch.as_tensor(indices, dtype=torch.int64, device=self.device())
        index = index.flatten()
        index = torch.where(index < 0, index + len(self), index)

        return InMemoryDataset(
            self.structures.select(index), self.transform, self.sources
        )

    def epoch_size(self) -> int:
        """Number of structures given in an epoch: each one once."""
        return len(self)

    def order(
        self, shuffle: bool = False, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Indices of the structures of an epoch, in the order they are given.

        Args:
            shuffle: If True, the structures are drawn in a random order.
            generator: Random number generator of the order, on any device.

        Returns:
            Indices on the device of the dataset, shape (epoch_size,).
        """
        device = self.device()

        if not shuffle:
            return torch.arange(len(self), device=device)

        # drawn on the device of the generator, which can be another one
        drawn_on = device if generator is None else generator.device
        order = torch.randperm(len(self), device=drawn_on, generator=generator)

        return order.to(device)

    def __len__(self) -> int:
        """Return the number of structures in the dataset."""
        return len(self.structures.num_atoms)

    def __getitem__(self, idx: Any) -> Structures:
        """Get structures by index.

        Supports int, slice, tensor, or iterable of indices, in any order. The
        structures are returned as one batch, in the order of the indices.
        """
        device = self.device()

        if isinstance(idx, slice):
            index = torch.arange(*idx.indices(len(self)), device=device)
        elif isinstance(idx, torch.Tensor):
            index = idx.to(torch.int64).flatten()
        else:
            index = torch.as_tensor(idx, dtype=torch.int64, device=device).flatten()

        # indices from the end, as for a list
        index = torch.where(index < 0, index + len(self), index)

        samples = self.structures.select(index)

        if self.transform is not None:
            samples = self.transform(samples)

        return samples

    def __getitems__(self, indices: list[int]) -> list[Structures]:
        """Get the structures of a batch of a DataLoader, selected in one call."""
        return [self[indices]]

    def batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[Structures]:
        """Batches of one epoch, without a DataLoader.

        Args:
            batch_size: Number of structures per batch.
            shuffle: If True, the structures are drawn in a random order.
            drop_last: If True, a last batch smaller than batch_size is not given.
            generator: Random number generator of the order, on any device.

        Yields:
            Batches of structures, on the device of the dataset.
        """
        for index in self.order(shuffle, generator).split(batch_size):
            if drop_last and len(index) < batch_size:
                return

            yield self[index]


class MixedDataset(InMemoryDataset):
    """Several datasets in memory, given in fixed shares in every batch.

    The structures of the datasets are held as one batch, one dataset after
    the other. What makes the mix is the order of an epoch: its structures go
    by groups of sum(counts), counts[i] of them from the dataset i. Batches of
    this size, or of a multiple of it, hold the shares asked.

    In a group the structures are in the order of the datasets: the ones of
    the first dataset, then the ones of the second.

    Made by MixedDataset.of, which is what auto_loader mixes datasets given
    with shares with.

    Attributes:
        sizes: Number of structures of each dataset.
        counts: Number of structures of each dataset in a group.
        epoch: When an epoch ends, see MixedDataset.of.
    """

    def __init__(
        self,
        structures: Structures,
        sizes: Sequence[int],
        counts: Sequence[int],
        epoch: Epoch = "shortest",
        transform: Callable[[Structures], Structures] | None = None,
        sources: Sequence[str] | None = None,
    ):
        super().__init__(structures, transform, sources)

        self.sizes = tuple(int(size) for size in sizes)
        self.counts = tuple(int(count) for count in counts)
        self.epoch: Epoch = epoch

        if len(self.sizes) != len(self.counts):
            raise ValueError("there must be one count per dataset")

        if sum(self.sizes) != len(self):
            raise ValueError("the sizes must be the ones of the datasets mixed")

        if min(self.counts) < 1:
            raise ValueError("each dataset must have at least one structure per batch")

        if epoch not in ("shortest", "longest"):
            raise ValueError('epoch must be "shortest" or "longest"')

        if min(size // count for size, count in zip(self.sizes, self.counts)) < 1:
            raise ValueError("a dataset is too small to fill its share of a batch")

    def num_groups(self) -> int:
        """Number of groups of sum(counts) structures in an epoch."""
        pairs = list(zip(self.sizes, self.counts))

        if self.epoch == "shortest":
            return min(size // count for size, count in pairs)

        return max(math.ceil(size / count) for size, count in pairs)

    def epoch_size(self) -> int:
        """Number of structures given in an epoch."""
        return self.num_groups() * sum(self.counts)

    def subset(self, indices: Indices) -> InMemoryDataset:
        """Dataset of some of the structures, which is not mixed any more."""
        plain = InMemoryDataset(self.structures, self.transform, self.sources)

        return plain.subset(indices)

    def order(
        self, shuffle: bool = False, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Indices of the structures of an epoch, by groups of sum(counts).

        Args:
            shuffle: If True, the structures of each dataset are drawn in a
                random order. Otherwise they are taken in their order.
            generator: Random number generator of the order, on any device.

        Returns:
            Indices on the device of the dataset, shape (epoch_size,).
        """
        device = self.device()
        drawn_on = device if generator is None else generator.device
        num_groups = self.num_groups()

        columns = []
        first = 0
        for size, count in zip(self.sizes, self.counts):
            needed = num_groups * count
            # a dataset smaller than what an epoch takes is gone through again
            passes = math.ceil(needed / size)

            if shuffle:
                drawn = [
                    torch.randperm(size, device=drawn_on, generator=generator)
                    for _ in range(passes)
                ]
                structures = torch.cat(drawn)[:needed]
            else:
                structures = torch.arange(size, device=drawn_on).repeat(passes)[:needed]

            columns.append((structures + first).view(num_groups, count))
            first += size

        return torch.cat(columns, dim=1).flatten().to(device)

    def batches(
        self,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        generator: torch.Generator | None = None,
    ) -> Iterator[Structures]:
        """Batches of one epoch, each one with the shares of the datasets.

        Args:
            batch_size: Number of structures per batch, a multiple of
                sum(counts).
            shuffle: If True, the structures are drawn in a random order.
            drop_last: If True, a last batch smaller than batch_size is not given.
            generator: Random number generator of the order, on any device.

        Raises:
            ValueError: If batch_size is not a multiple of sum(counts).
        """
        if batch_size % sum(self.counts) != 0:
            raise ValueError(
                f"batches of {batch_size} structures cannot hold {self.counts} "
                "structures of each dataset: give a multiple of their sum"
            )

        return super().batches(batch_size, shuffle, drop_last, generator)

    @staticmethod
    def counts_of(shares: Sequence[float | int], batch_size: int) -> tuple[int, ...]:
        """Number of structures of each dataset in a batch, from their shares.

        Fractions are shared out by largest remainder, so that they sum to
        batch_size.

        Args:
            shares: Fractions summing to 1, or numbers of structures summing
                to batch_size.
            batch_size: Number of structures of a batch.

        Raises:
            ValueError: If a share is not positive, if the numbers do not sum
                to batch_size or the fractions to 1, or if a dataset has no
                structure in a batch.

        Examples:
            >>> MixedDataset.counts_of([0.33, 0.33, 0.34], 100)
            (33, 33, 34)
            >>> MixedDataset.counts_of([96, 32], 128)
            (96, 32)
        """
        for share in shares:
            if isinstance(share, bool) or not share > 0:
                raise ValueError(f"a share is positive, not {share}")

        if all(isinstance(share, int) for share in shares):
            counts = [int(share) for share in shares]
            if sum(counts) != batch_size:
                raise ValueError(
                    f"the numbers of structures of the shares, {counts}, must sum "
                    f"to the batch size, {batch_size}"
                )
        else:
            if not math.isclose(sum(shares), 1.0, abs_tol=1e-6):
                raise ValueError(
                    f"the fractions of the shares, {list(shares)}, must sum to 1"
                )
            parts = [share * batch_size for share in shares]
            counts = [math.floor(part) for part in parts]
            # the structures left go to the largest remainders
            order = sorted(range(len(parts)), key=lambda i: counts[i] - parts[i])
            for index in order[: batch_size - sum(counts)]:
                counts[index] += 1

        for position, count in enumerate(counts):
            if count < 1:
                raise ValueError(
                    f"the dataset {position} has no structure in a batch of "
                    f"{batch_size}: give it a larger share"
                )

        return tuple(counts)

    @classmethod
    def of(
        cls,
        datasets: Sequence[InMemoryDataset],
        counts: Sequence[int],
        epoch: Epoch = "shortest",
        *,
        transform: Callable[[Structures], Structures] | None = None,
    ) -> "MixedDataset":
        """Mix datasets, with a fixed number of structures of each one per batch.

        A large dataset then does not drown a small one: every batch of
        sum(counts) structures holds counts[i] structures of the dataset i.

        Args:
            datasets: Datasets in memory, on the same device. Their transforms
                are not kept.
            counts: Number of structures of each dataset in a batch.
            epoch: When an epoch ends. "shortest": when a dataset cannot fill its
                share of a batch any more, no structure is given twice, and with
                a random order the larger datasets give other structures at each
                epoch. "longest": when every structure of every dataset has been
                given, the smaller datasets are gone through several times.
            transform: Optional transform applied to each batch of structures.

        Returns:
            The mixed dataset, read with batches. auto_loader builds it for
            datasets given with shares, see counts.

        Examples:
            One crystal and two molecules per batch of 3: three batches, until
            the crystals run out.

            >>> diamonds = Structures.collate([Structures.diamond()] * 3)
            >>> crystals = InMemoryDataset(diamonds)
            >>> waters = Structures.collate([Structures.water()] * 20)
            >>> molecules = InMemoryDataset(waters)
            >>> mixed = MixedDataset.of([crystals, molecules], [1, 2])
            >>> [batch.num_atoms.tolist() for batch in mixed.batches(3, shuffle=True)]
            [[8, 3, 3], [8, 3, 3], [8, 3, 3]]

            Until every molecule has been given: the crystals are given again.

            >>> mixed = MixedDataset.of([crystals, molecules], [1, 2], epoch="longest")
            >>> len(list(mixed.batches(3))), mixed.epoch_size()
            (10, 30)
        """
        together = InMemoryDataset.concat(datasets)
        sizes = [len(dataset) for dataset in datasets]

        return cls(
            together.structures, sizes, counts, epoch, transform, together.sources
        )
