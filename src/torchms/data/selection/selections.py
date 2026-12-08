"""Selections of a dataset, and the JSON file which keeps them.

They are made by a pipeline, see torchms.data.selection.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import torch
from jaxtyping import Int

from torchms.cache import cache_directory
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.memory import InMemoryDataset

Dataset = HDF5Dataset | InMemoryDataset


@dataclass(frozen=True)
class Selection:
    """Some structures of a dataset, and the nodes which selected them.

    A selection is given to a node of a pipeline, and the selection of a leaf
    is returned by Node.select.

    Attributes:
        indices: Positions of the structures in the dataset given to
            Node.select, on the CPU, in ascending order without duplicates,
            shape (n,).
        steps: Its route: the nodes from the first node of the pipeline to
            the selection, the key of each node and of the child taken, see
            Node.key. Two selections of the same dataset made by the same
            steps are the same.
    """

    indices: Int[torch.Tensor, "n"]
    steps: tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.indices)


@dataclass(frozen=True)
class Selections:
    """Named selections of a dataset.

    Attributes:
        num_structures: Number of structures of the dataset.
        selections: The selections by name.
        pipeline: The pipeline which made them, as Node.to_mapping writes it,
            None if it is not known or cannot be written.
        code: Version of the code of the pipeline, see Node.code.
        dataset: The dataset the selections are made on, which subset gives
            the parts of: the one given to Node.select, or to bind. None for
            selections read from their file alone. It is not written to the
            file, and two selections are equal whatever their dataset.
        FORMAT: What a file of selections says it is.
        VERSION: Version of the layout of the file.
    """

    num_structures: int
    selections: dict[str, Selection]
    pipeline: str | dict[str, Any] | None = None
    code: dict[str, str] = field(default_factory=dict)
    dataset: Dataset | None = field(default=None, repr=False, compare=False)

    FORMAT: ClassVar[str] = "torchms-selections"
    VERSION: ClassVar[int] = 2

    def __getitem__(self, name: str) -> Int[torch.Tensor, "n"]:
        """Indices of the structures of a selection, in the dataset."""
        return self.selections[name].indices

    def __contains__(self, name: str) -> bool:
        return name in self.selections

    def subset(self, name: str) -> Dataset:
        """The part of the dataset of a selection, named after it.

        It is a subset of the dataset (see HDF5Dataset.subset), with its
        transform, whose source is named after the selection, in
        dataset.sources once in memory. A part of a dataset in memory of
        several sources keeps their names. auto_loader takes the pipeline
        instead, Source(dataset, pipeline), and names the part
        "<source>/<selection>".

        Raises:
            KeyError: If there is no selection of this name.
            ValueError: If the selections are not bound to a dataset.

        Examples:
            >>> from torchms.data.batching import Structures
            >>> from torchms.data.selection import Leaf, Split
            >>> dataset = InMemoryDataset(Structures.collate([Structures.water()] * 10))
            >>> split = Split((0.8, 0.2), children=(Leaf("train"), Leaf("test")))
            >>> test = split.select(dataset, cache=False, device="cpu").subset("test")
            >>> len(test), test.sources
            (2, ('test',))
        """
        if self.dataset is None:
            raise ValueError(
                "the selections are not bound to a dataset: selections.bind(dataset)"
            )

        part = self.dataset.subset(self[name])

        if isinstance(part, InMemoryDataset) and len(part.sources) > 1:
            # each structure keeps the source it comes from
            return part

        return part.named(name)

    def bind(self, dataset: Dataset) -> Selections:
        """The selections bound to the dataset they are made on, see subset.

        Raises:
            ValueError: If the dataset has another number of structures.
        """
        if len(dataset) != self.num_structures:
            raise ValueError(
                f"the selections are the ones of a dataset of "
                f"{self.num_structures} structures, not {len(dataset)}"
            )

        return dataclasses.replace(self, dataset=dataset)

    def names(self) -> list[str]:
        """Names of the selections."""
        return list(self.selections)

    def routes(self) -> dict[str, tuple[str, ...]]:
        """The steps of each selection, by name: the ones of Node.routes."""
        return {name: selection.steps for name, selection in self.selections.items()}

    @staticmethod
    def default_file(dataset: Dataset, digest: str) -> str | None:
        """The file of the selections of a pipeline on a dataset, by default.

        Next to the file of the dataset, "<stem>.selections.<digest>.json", in
        the cache of torchms (see torchms.cache.cache_directory) for a file of
        the cache of Hugging Face, or for a file in a directory which cannot
        be written. The selections of some rows of the file, a filtered
        dataset for instance, have their own file: its name has a hash of the
        rows, ".rows-<hash>", see rows_tag.

        Args:
            dataset: The dataset given to Node.select.
            digest: The digest of the pipeline, see Node.digest.

        Returns:
            The file, None for a dataset in memory: it has no file to name
            its selections after.

        Examples:
            >>> import tempfile
            >>> from torchms.data.batching import Structures
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     file = os.path.join(directory, "mp-20.hdf5")
            ...     HDF5Dataset.from_structures(file, Structures.diamond())
            ...     dataset = HDF5Dataset(file)
            ...     os.path.basename(Selections.default_file(dataset, "3f9a1c0b7e2d"))
            'mp-20.selections.3f9a1c0b7e2d.json'
        """
        if not isinstance(dataset, HDF5Dataset):
            return None

        directory, name = os.path.split(os.path.abspath(dataset.hdf5_file))
        stem = os.path.splitext(name)[0]
        if dataset.indices is not None:
            stem = f"{stem}.{Selections.rows_tag(dataset.indices)}"

        hub = Selections.hub_directory(dataset.hdf5_file)
        if hub is not None:
            directory = hub
        elif not os.access(directory, os.W_OK):
            path = hashlib.sha256(os.path.abspath(dataset.hdf5_file).encode())
            directory = os.path.join(
                cache_directory(), "selections", "local", path.hexdigest()[:12]
            )

        return os.path.join(directory, f"{stem}.selections.{digest}.json")

    @staticmethod
    def rows_tag(rows: np.ndarray) -> str:
        """The part of the name of a file of selections which says its rows.

        A hash of the rows, in their order: the selections are positions in
        the dataset, another order is another file.

        Examples:
            >>> Selections.rows_tag(np.array([0, 2, 5]))
            'rows-f62528b597c4'
        """
        rows = np.ascontiguousarray(rows, dtype=np.int64)

        return f"rows-{hashlib.sha256(rows.tobytes()).hexdigest()[:12]}"

    @staticmethod
    def hub_directory(hdf5_file: str | os.PathLike) -> str | None:
        """The directory of the selections of a file of the Hugging Face cache.

        A file downloaded from Hugging Face is in its cache,
        ".../datasets--<org>--<name>/snapshots/<commit>/<filename>", which
        can be cleaned at any time: its selections go to the cache of torchms,
        "selections/<org>--<name>/<commit>", a directory per revision.

        Returns:
            The directory, None for a file which is not in the cache of
            Hugging Face.

        Examples:
            >>> file = "/hf/datasets--org--mp-20/snapshots/abc123/all.hdf5"
            >>> os.path.relpath(Selections.hub_directory(file), cache_directory())
            'selections/org--mp-20/abc123'
            >>> Selections.hub_directory("/data/mp-20/all.hdf5") is None
            True
        """
        parts = os.path.abspath(hdf5_file).split(os.sep)

        # the last "snapshots" of the path, after the directory of a repository
        for index in range(len(parts) - 3, 0, -1):
            repository = parts[index - 1]
            if parts[index] == "snapshots" and repository.startswith(
                ("datasets--", "models--", "spaces--")
            ):
                # "datasets--<org>--<name>" to "<org>--<name>"
                name = repository.split("--", 1)[1]
                return os.path.join(
                    cache_directory(), "selections", name, *parts[index + 1 : -1]
                )

        return None

    def save(self, file: str | os.PathLike) -> None:
        """Write the selections to a JSON file, replacing it.

        Its directory is created if it does not exist. The file is written
        next to it then moved: it is never left half written.
        """
        content = {
            "format": self.FORMAT,
            "version": self.VERSION,
            "num_structures": self.num_structures,
            "pipeline": self.pipeline,
            "code": self.code,
            "selections": {
                name: {
                    "steps": list(selection.steps),
                    "indices": selection.indices.tolist(),
                }
                for name, selection in self.selections.items()
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)

        # one per process: two processes can write the same file
        temporary = f"{os.fspath(file)}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as output:
            json.dump(content, output)
        os.replace(temporary, file)

    @classmethod
    def load(
        cls, file: str | os.PathLike, num_structures: int | None = None
    ) -> Selections:
        """Read the selections of a JSON file written by save.

        Args:
            file: The file.
            num_structures: Number of structures of the dataset, to check that
                the selections were made for it.

        Raises:
            ValueError: If the file is not a file of selections, if it was
                made for a dataset of another size, or if the indices of a
                selection are not structures of the dataset in ascending
                order without duplicates.
        """
        with open(file, "r", encoding="utf-8") as source:
            content = json.load(source)

        if content.get("format") != cls.FORMAT or content.get("version") != cls.VERSION:
            raise ValueError(
                f"{os.fspath(file)} is not a file of selections of version "
                f"{cls.VERSION}"
            )

        size = int(content["num_structures"])
        if num_structures is not None and size != num_structures:
            raise ValueError(
                f"the selections of {os.fspath(file)} are the ones of a dataset "
                f"of {size} structures, not {num_structures}"
            )

        selections = {}
        for name, saved in content["selections"].items():
            indices = torch.tensor(saved["indices"], dtype=torch.int64)

            # the indices of a selection, as save writes them: structures of
            # the dataset in ascending order, without duplicates
            if indices.dim() != 1:
                raise ValueError(f'selection "{name}": indices must be a list')
            if len(indices) > 0 and (int(indices[0]) < 0 or int(indices[-1]) >= size):
                raise ValueError(
                    f'selection "{name}": indices must be between 0 and {size}'
                )
            if bool((indices[1:] <= indices[:-1]).any()):
                raise ValueError(
                    f'selection "{name}": indices must be ascending, without '
                    "duplicates"
                )

            selections[name] = Selection(indices, tuple(saved["steps"]))

        return cls(
            size, selections, content.get("pipeline"), dict(content.get("code", {}))
        )
