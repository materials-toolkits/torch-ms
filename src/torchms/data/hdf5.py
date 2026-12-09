"""HDF5 dataset implementation for loading and saving structures."""

import dataclasses
import os
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, Union
import logging

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from torchms.extras import import_extra

from .batching import Structures

if TYPE_CHECKING:
    from .loader.node import Node
    from .loader.outputs import Outputs

logger = logging.getLogger(__name__)

# group of the file holding the properties of Structures.properties
PROPERTIES_GROUP = "properties"

# rows are read as one block of the file when the block is at most this many
# times larger than what is asked: h5py reads scattered rows chunk by chunk,
# slower than the whole block up to about one row in a thousand
DENSE_BLOCK = 1000

# rows of the file read at most at once, a window: bounds the memory of a block
READ_WINDOW = 1 << 22

# indices of structures of a dataset
Indices = torch.Tensor | np.ndarray | Sequence[int]


def as_indices(indices: Indices, length: int) -> np.ndarray:
    """Indices of structures of a dataset as an array, checked.

    Args:
        indices: Indices of structures, in any order, from the end if they are
            negative.
        length: Number of structures of the dataset.

    Returns:
        Indices between 0 and length, shape (n,), int64.

    Raises:
        IndexError: If an index is not a structure of the dataset.

    Examples:
        >>> as_indices(torch.tensor([2, -1]), 4)
        array([2, 3])
    """
    if isinstance(indices, torch.Tensor):
        indices = indices.cpu().numpy()

    array = np.asarray(indices, dtype=np.int64).reshape(-1)
    array = np.where(array < 0, array + length, array)

    if len(array) > 0 and (array.min() < 0 or array.max() >= length):
        raise IndexError(f"indices must be structures of a dataset of {length}")

    return array


class HDF5Dataset(Dataset):
    """HDF5 dataset for loading structures, crystals or molecules, from HDF5 files.

    The file is opened once in each process which reads the dataset: the
    dataset can be given to a DataLoader with several workers, and pickled.

    A DataLoader batches it without sampler nor collate function. The
    structures of a batch are read in one call and the transform is applied
    once, to the whole batch.

    A dataset can be some of the structures of its file only: the part of a
    split, or the structures kept by a pipeline. See subset.

    Args:
        hdf5_file: Path of the HDF5 file.
        transform: Optional transform applied to each batch of structures read:
            augmentations, graph construction (torchms.graph.transforms).
        indices: Rows of the file which are the structures of the dataset, in
            their order, shape (n,). Every structure of the file by default.

    Examples:
        >>> import tempfile
        >>> from torch.utils.data import DataLoader
        >>> batch = Structures.collate([Structures.diamond(), Structures.zincblende()])
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     file = os.path.join(directory, "structures.hdf5")
        ...     HDF5Dataset.from_structures(file, [batch, batch])
        ...     loader = DataLoader(HDF5Dataset(file), batch_size=3, shuffle=True)
        ...     [len(structures.num_atoms) for structures in loader]
        [3, 1]
    """

    def __init__(
        self,
        hdf5_file: str | os.PathLike,
        transform: Callable[[Structures], Structures] | None = None,
        indices: Indices | None = None,
    ):
        self.hdf5_file = os.fspath(hdf5_file)
        self.transform = transform
        self.indices: np.ndarray | None = None

        self._data_file: h5py.File | None = None
        self._pid: int | None = None

        # opened now, to fail here if the file cannot be read
        num_rows = self.dataset("num_atoms").shape[0]

        if indices is not None:
            self.indices = as_indices(indices, num_rows)

    @property
    def data_file(self) -> h5py.File:
        """The HDF5 file, opened in the current process.

        A file opened in another process, before a fork, is not used: an open
        HDF5 file must not be shared between processes.
        """
        if self._data_file is None or self._pid != os.getpid():
            self._data_file = h5py.File(self.hdf5_file, "r")
            self._pid = os.getpid()

        return self._data_file

    def __getstate__(self) -> dict[str, Any]:
        """State to pickle: an open file cannot be, it is opened again."""
        state = self.__dict__.copy()
        state["_data_file"] = None
        state["_pid"] = None
        return state

    def dataset(self, name: str) -> h5py.Dataset:
        """Get a dataset of the file by name.

        Raises:
            KeyError: If the file has no dataset with this name.
        """
        dataset = self.data_file[name]

        if not isinstance(dataset, h5py.Dataset):
            raise KeyError(f'"{name}" is not a dataset of {self.hdf5_file}')

        return dataset

    def __len__(self) -> int:
        """Return the number of structures in the dataset."""
        if self.indices is not None:
            return len(self.indices)

        return self.dataset("num_atoms").shape[0]

    def rows(self, indices: np.ndarray) -> np.ndarray:
        """Rows of the file of structures of the dataset.

        The arrays of the file (see dataset) have a row per structure of the
        file, which are not the structures of a subset.

        Args:
            indices: Indices of structures of the dataset, shape (n,).

        Returns:
            Their rows in the arrays of the file, shape (n,).
        """
        if self.indices is None:
            return indices

        return self.indices[indices]

    def subset(self, indices: Indices) -> "HDF5Dataset":
        """Dataset of some of the structures, reading the same file.

        Args:
            indices: Indices of the structures kept, in the order they will
                have, shape (n,).

        Returns:
            A dataset of these structures, with the same transform. Nothing
            is copied.

        Examples:
            >>> import tempfile
            >>> batch = Structures.collate([Structures.diamond(), Structures.water()])
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     file = os.path.join(directory, "structures.hdf5")
            ...     HDF5Dataset.from_structures(file, [batch, batch])
            ...     subset = HDF5Dataset(file).subset([3, 0])
            ...     len(subset), subset[:].num_atoms, subset.subset([1])[0].num_atoms
            (2, tensor([3, 8]), tensor([8]))
        """
        rows = self.rows(as_indices(indices, len(self)))

        return HDF5Dataset(self.hdf5_file, self.transform, rows)

    def with_transform(
        self, transform: Callable[[Structures], Structures] | None
    ) -> "HDF5Dataset":
        """The same dataset with another transform."""
        return HDF5Dataset(self.hdf5_file, transform, self.indices)

    def select(
        self,
        pipeline: "Node | str | os.PathLike",
        cache: str | os.PathLike | bool = True,
    ) -> "Outputs":
        """The outputs of a pipeline of selections, each one a dataset.

        load_dataset(name, select=pipeline) does the same from a name or a
        path. The selections are computed once, then kept in a JSON file:
        next to the
        file of the dataset by default.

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
            >>> import tempfile
            >>> from torchms.data.loader import Output, Part, Split
            >>> split = Split(Part(Output("train"), 0.8), Part(Output("val"), 0.2))
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     file = os.path.join(directory, "structures.hdf5")
            ...     HDF5Dataset.from_structures(file, [Structures.water()] * 10)
            ...     outputs = HDF5Dataset(file).select(split)
            ...     len(outputs["train"]), len(outputs["val"])
            (8, 2)
        """
        # the loader is built on the datasets, it is imported when it is used
        from torchms.data.loader.outputs import (  # pylint: disable=import-outside-toplevel
            Outputs,
        )

        return Outputs.of(self, pipeline, cache)

    def has_pbc(self) -> bool:
        """Whether the file says which structures are periodic.

        A file without it holds crystals only: every structure is periodic.
        """
        return "pbc" in self.data_file

    def property_names(self) -> list[str]:
        """Names of the properties of the file read in Structures.properties."""
        group = self.data_file.get(PROPERTIES_GROUP)

        if not isinstance(group, h5py.Group):
            return []

        return list(group.keys())

    def read(self, name: str, indices: np.ndarray) -> torch.Tensor:
        """Read rows of a dataset of the file, in any order.

        HDF5 reads rows in ascending order without duplicates: other indices
        are read sorted, then put back in the order asked. Rows close to each
        other are read as one block.

        Args:
            name: Name of the dataset.
            indices: Indices of the rows, shape (n,). In any order, the same
                row can be asked several times.

        Returns:
            Rows in the order of indices, shape (n, ...).
        """
        dataset = self.dataset(name)

        if len(indices) == 0:
            return torch.from_numpy(dataset[indices])

        # sorted rows without duplicates, put back in the order asked after
        inverse = None
        if len(indices) > 1 and not bool((indices[1:] > indices[:-1]).all()):
            indices, inverse = np.unique(indices, return_inverse=True)

        parts = []
        start = 0
        while start < len(indices):
            # the rows of a window of the file
            end = int(np.searchsorted(indices, indices[start] + READ_WINDOW))
            rows = indices[start:end]
            first, last = int(rows[0]), int(rows[-1])

            if last - first + 1 == len(rows):
                parts.append(dataset[first : last + 1])
            elif last - first + 1 <= DENSE_BLOCK * len(rows):
                # rows close enough: the block is read, and they are taken from it
                parts.append(dataset[first : last + 1][rows - first])
            else:
                # a few rows far from each other
                parts.append(dataset[rows])
            start = end

        values = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if inverse is not None:
            values = values[inverse]

        return torch.from_numpy(values)

    def __getitem__(self, idx):
        """Get structures by index.

        Supports int, slice, tensor, or iterable of indices, in any order. The
        structures are returned as one batch, in the order of the indices.
        """
        if isinstance(idx, slice):
            indices = np.arange(*idx.indices(len(self)), dtype=np.int64)
        elif isinstance(idx, torch.Tensor):
            indices = idx.type(torch.int64).flatten().cpu().numpy()
        else:
            indices = np.array(idx, dtype=np.int64).reshape(-1)

        # indices from the end, as for a list
        indices = np.where(indices < 0, indices + len(self), indices)

        # the rows of the file of the structures asked
        indices = self.rows(indices)

        # Load structure data from indices
        lattice = self.read("lattice", indices)
        num_atoms = self.read("num_atoms", indices)
        ptr = self.read("ptr", indices)
        total_energy = self.read("total_energy", indices)
        energy_above_hull = self.read("energy_above_hull", indices)
        band_gap = self.read("band_gap", indices)
        formation_energy_per_atom = self.read("formation_energy_per_atom", indices)
        pbc = self.read("pbc", indices) if self.has_pbc() else None
        properties = {
            name: self.read(f"{PROPERTIES_GROUP}/{name}", indices)
            for name in self.property_names()
        }

        # Computing indices of atoms in the dataset
        batch = torch.arange(num_atoms.shape[0], dtype=torch.int64).repeat_interleave(
            num_atoms
        )
        atoms_idx = torch.arange(batch.shape[0], dtype=torch.int64)
        atoms_ptr = F.pad(num_atoms.cumsum(0), (1, 0), value=0)
        atoms_idx += ptr[batch] - atoms_ptr[batch]

        # Load atoms from atom's indices
        x = self.read("x", atoms_idx.numpy())
        z = self.read("z", atoms_idx.numpy())

        # Build validated structures
        samples = Structures(
            lattice=lattice,
            x=x,
            z=z,
            num_atoms=num_atoms,
            batch=batch,
            ptr=atoms_ptr,
            total_energy=total_energy,
            energy_above_hull=energy_above_hull,
            band_gap=band_gap,
            formation_energy_per_atom=formation_energy_per_atom,
            pbc=pbc,
            properties=properties,
            _validate=True,
        )

        if self.transform is not None:
            samples = self.transform(samples)

        return samples

    def __getitems__(self, indices: list[int]) -> list[Structures]:
        """Get the structures of a batch of a DataLoader.

        Called by a DataLoader with a batch size instead of __getitem__ on each
        index: the structures are read in one call and transformed once.

        Args:
            indices: Indices of the structures of the batch, in any order.

        Returns:
            List of one batch of structures, for the collate function.
        """
        return [self[indices]]

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        filename: str,
        transform: Callable[[Structures], Structures] | None = None,
        **kwargs: Any,
    ) -> "HDF5Dataset":
        """Load a preprocessed dataset from a Hugging Face dataset repository.

        Requires huggingface_hub (pip install torchms[hub]).

        Args:
            repo_id: Repository name, e.g. "user/dataset".
            filename: Path of the HDF5 file inside the repository.
            transform: Optional transform to apply to structures.
            **kwargs: Forwarded to huggingface_hub.hf_hub_download
                (revision, token, cache_dir, ...).
        """
        hub = import_extra(
            "huggingface_hub",
            "hub",
            "HDF5Dataset.from_hub, which downloads from Hugging Face,",
            "Without it, a file downloaded by other means is read with "
            'HDF5Dataset("file.hdf5").',
        )

        hdf5_file = hub.hf_hub_download(
            repo_id, filename, repo_type="dataset", **kwargs
        )
        return cls(hdf5_file, transform=transform)

    @classmethod
    def get_tensor_type(cls, annotated_type: str) -> Union[torch.dtype, None]:
        """Get torch dtype from annotated type string."""
        types = {
            "LongTensor": np.int64,
            "FloatTensor": np.float32,
            "Bool[": np.bool_,
            "Int[": np.int64,
            "Float[": np.float32,
        }

        # a dictionary of tensors is not a tensor
        if annotated_type.startswith("dict["):
            return None

        for annot, dtype in types.items():
            if annot in annotated_type:
                return dtype

        return None

    @classmethod
    def _field_tensor(
        cls, structures: Structures, name: str, atoms_offset: int
    ) -> torch.Tensor:
        """Get a field as stored on disk.

        "ptr" is stored as the global index of the first atom of each structure,
        so batches can be appended one after the other.
        """
        if name.startswith(f"{PROPERTIES_GROUP}/"):
            name = name.split("/", maxsplit=1)[1]
            # pylint: disable-next=protected-access
            return structures._properties_of([name])[name].cpu()

        tensor = getattr(structures, name).cpu()

        if name == "ptr":
            tensor = tensor[:-1] + atoms_offset

        return tensor

    @classmethod
    def from_structures(
        cls, hdf5_file: str | os.PathLike, structures: Structures | Iterable[Structures]
    ):
        """Save structures to HDF5 file.

        The properties of Structures.properties saved are the ones of the
        first structures. They are NaN for the next ones without them.

        Raises:
            ValueError: If structures have a property the first ones do not.
        """
        if isinstance(structures, Structures):
            iterator = iter((structures,))
        else:
            iterator = iter(structures)

        try:
            first = next(iterator)
        except StopIteration:
            logger.warning(f'Empty iterator when building "{hdf5_file}"')
            return

        data_file = h5py.File(hdf5_file, "w")

        datasets = {}
        for field in dataclasses.fields(Structures):
            # the source is the place of a dataset among the ones combined,
            # not a field of its file
            if field.name.startswith("_") or field.name == "source":
                continue

            dtype = cls.get_tensor_type(str(field.type))

            if dtype is None:
                continue

            tensor = cls._field_tensor(first, field.name, 0)

            dataset = data_file.create_dataset(
                field.name,
                tensor.shape,
                maxshape=(None, *tensor.shape[1:]),
                dtype=dtype,
            )
            dataset[...] = tensor

            offset = tensor.shape[0]
            datasets[field.name] = (dataset, offset)

        names = list(first.properties)
        for name in names:
            tensor = first.properties[name].cpu()
            dataset = data_file.create_dataset(
                f"{PROPERTIES_GROUP}/{name}",
                tensor.shape,
                maxshape=(None,),
                dtype=np.float32,
            )
            dataset[...] = tensor
            datasets[f"{PROPERTIES_GROUP}/{name}"] = (dataset, tensor.shape[0])

        atoms_offset = int(first.num_atoms.sum())

        for struct in iterator:
            unknown = sorted(set(struct.properties) - set(names))
            if len(unknown) > 0:
                data_file.close()
                raise ValueError(
                    f"properties {unknown} are not properties of the first "
                    f'structures saved in "{hdf5_file}"'
                )

            for name, (dataset, offset) in datasets.items():
                tensor = cls._field_tensor(struct, name, atoms_offset)

                new_size = offset + tensor.shape[0]
                dataset.resize(new_size, axis=0)
                dataset[offset:new_size, ...] = tensor

                datasets[name] = (dataset, new_size)

            atoms_offset += int(struct.num_atoms.sum())

        data_file.close()
