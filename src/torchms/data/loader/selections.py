"""Selections of a dataset, and the JSON file which keeps them.

They are made by a pipeline, see torchms.data.loader.
"""

from __future__ import annotations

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

    A selection is given to a node of a pipeline, and the selection of an output
    is returned by Node.selections.

    Attributes:
        indices: Positions of the structures in the dataset given to
            Node.selections, on the CPU, in ascending order without duplicates,
            shape (n,).
        routes: The routes which selected it, one per Output of its name: the
            nodes from the first node of the pipeline to the output, the key of
            each node and of the child taken, see Node.key. A selection given
            to a node has one route, the steps above it. Two selections of the
            same dataset made by the same routes are the same.
    """

    indices: Int[torch.Tensor, "n"]
    routes: tuple[tuple[str, ...], ...] = ((),)

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def steps(self) -> tuple[str, ...]:
        """The route of a selection given to a node, see routes.

        Raises:
            ValueError: If the selection was made by several outputs of the
                same name, joined: it has several routes.
        """
        if len(self.routes) != 1:
            raise ValueError(
                f"the selection has {len(self.routes)} routes, joined by the "
                "name of their outputs: see routes"
            )

        return self.routes[0]

    def join(self, other: Selection) -> Selection:
        """The structures of two selections, by outputs of the same name.

        A structure of both is in the result once.

        Examples:
            >>> a = Selection(torch.tensor([0, 2, 5]), (("a",),))
            >>> b = Selection(torch.tensor([2, 3]), (("b",),))
            >>> joined = a.join(b)
            >>> joined.indices, joined.routes
            (tensor([0, 2, 3, 5]), (('a',), ('b',)))
        """
        # unique sorts: the indices stay ascending, without duplicates
        indices = torch.unique(torch.cat([self.indices, other.indices]))

        return Selection(indices, self.routes + other.routes)

    @staticmethod
    def merged(
        results: dict[str, Selection], below: dict[str, Selection]
    ) -> dict[str, Selection]:
        """The selections named below several children, joined by name.

        Args:
            results: The selections of the children before.
            below: The ones of the next child.
        """
        merged = dict(results)
        for name, selection in below.items():
            merged[name] = (
                selection if name not in merged else merged[name].join(selection)
            )

        return merged


@dataclass(frozen=True)
class Selections:
    """Named selections of a dataset.

    Attributes:
        num_structures: Number of structures of the dataset.
        selections: The selections by name.
        pipeline: The pipeline which made them, as Node.to_mapping writes it,
            None if it is not known or cannot be written.
        code: Version of the code of the pipeline, see Node.code.
        FORMAT: What a file of selections says it is.
        VERSION: Version of the layout of the file.
    """

    num_structures: int
    selections: dict[str, Selection]
    pipeline: str | dict[str, Any] | None = None
    code: dict[str, str] = field(default_factory=dict)

    FORMAT: ClassVar[str] = "torchms-selections"
    VERSION: ClassVar[int] = 3
    # the versions read: 2 has one route per selection, its "steps"
    READ_VERSIONS: ClassVar[tuple[int, ...]] = (2, 3)

    def __getitem__(self, name: str) -> Int[torch.Tensor, "n"]:
        """Indices of the structures of a selection, in the dataset.

        The dataset of the selection is dataset.subset(selections[name]),
        which dataset.select(pipeline)[name] gives, see Outputs.

        Raises:
            KeyError: If there is no selection of this name.

        Examples:
            >>> from torchms.data.batching import Structures
            >>> from torchms.data.loader import Output, Split
            >>> dataset = InMemoryDataset(Structures.collate([Structures.water()] * 10))
            >>> split = Split(Output("train"), Output("test"), ratios=(0.8, 0.2))
            >>> selections = split.selections(dataset, cache=False)
            >>> selections["test"]
            tensor([2, 6])
            >>> len(dataset.subset(selections["test"]))
            2
        """
        return self.selections[name].indices

    def __contains__(self, name: str) -> bool:
        return name in self.selections

    def names(self) -> list[str]:
        """Names of the selections."""
        return list(self.selections)

    def routes(self) -> dict[str, tuple[tuple[str, ...], ...]]:
        """The routes of each selection, by name: the ones of Node.routes."""
        return {name: selection.routes for name, selection in self.selections.items()}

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
            dataset: The dataset given to Node.selections.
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

        if len(dataset.files) > 1:
            return Selections.union_file(dataset, digest)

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
    def union_file(dataset: HDF5Dataset, digest: str) -> str:
        """The file of the selections of a pipeline on a dataset of several files.

        In the cache of torchms, "selections/union/<hash>/", where the hash
        says the files in their order: a file of Hugging Face by its
        repository and its revision, which do not depend on where its cache
        is, another file by its absolute path. The selections of some of its
        rows have their own file, as for one file, see default_file.

        Args:
            dataset: A dataset of several files, see HDF5Dataset.concat.
            digest: The digest of the pipeline, see Node.digest.

        Examples:
            >>> import tempfile
            >>> from torchms.data.batching import Structures
            >>> with tempfile.TemporaryDirectory() as directory:
            ...     files = [os.path.join(directory, f"{n}.hdf5") for n in "ab"]
            ...     for file in files:
            ...         HDF5Dataset.from_structures(file, Structures.diamond())
            ...     both = HDF5Dataset(files)
            ...     file = Selections.union_file(both, "3f9a1c0b7e2d")
            >>> os.path.relpath(file, cache_directory()).split(os.sep)[:2]
            ['selections', 'union']
            >>> os.path.basename(file)
            'union.selections.3f9a1c0b7e2d.json'
        """
        names = []
        for file in dataset.files:
            hub = Selections.hub_directory(file)
            if hub is None:
                names.append(os.path.abspath(file))
            else:
                # the repository, its revision and the file in it
                where = os.path.relpath(hub, cache_directory())
                names.append(f"hub:{where}/{os.path.basename(file)}")

        path = hashlib.sha256("\n".join(names).encode()).hexdigest()[:12]
        directory = os.path.join(cache_directory(), "selections", "union", path)

        stem = "union"
        if dataset.indices is not None:
            stem = f"{stem}.{Selections.rows_tag(dataset.indices)}"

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
                    "routes": [list(route) for route in selection.routes],
                    "indices": selection.indices.tolist(),
                }
                for name, selection in self.selections.items()
            },
        }

        os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)

        # one per process: two processes can write the same file
        temporary = f"{os.fspath(file)}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as output:
            # dumps encodes in C, dump in Python: several times slower
            output.write(json.dumps(content))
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

        version = content.get("version")
        if content.get("format") != cls.FORMAT or version not in cls.READ_VERSIONS:
            raise ValueError(
                f"{os.fspath(file)} is not a file of selections of version "
                f"{' or '.join(str(read) for read in cls.READ_VERSIONS)}"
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

            if version == 2:
                routes = (tuple(saved["steps"]),)
            else:
                routes = tuple(tuple(route) for route in saved["routes"])
            selections[name] = Selection(indices, routes)

        return cls(
            size, selections, content.get("pipeline"), dict(content.get("code", {}))
        )
