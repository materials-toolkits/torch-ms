"""DataConfig: the data of a training in one YAML file, its datasets and its loaders.

The datasets, each with the pipeline which selects it written in place, then
the loaders, each with the outputs of the datasets it takes:

```yaml
datasets:
  mp20:                                 # a name of yours, used by the loaders
    source: mp-20                       # a published name, or the path of an HDF5 file
    select:                             # the pipeline, as pipeline.save writes it
      torchms.data.loader.StandardSplit:
        nodes: [train, val, test]
loaders:
  train:
    batch_size: 128
    shuffle: true
    datasets:                           # a dataset above, one of its outputs, its share
      - {dataset: mp20, output: train}
  val:
    batch_size: 512
    datasets:
      - {dataset: mp20, output: val}
```

```python
config = DataConfig.load("train.yaml")
loaders = config.make_loaders(transform=AddRadiusGraph(5.0))   # by name: train, val
```

The transforms and the augmentations are objects: they are given to
make_loaders, not written in the file.
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, get_args, get_type_hints

import torch
import yaml

from torchms.config import InvalidConfig, _build
from torchms.data.datasets import load_dataset
from torchms.data.loader.auto import AutoLoader, auto_loader
from torchms.data.loader.config import Transform
from torchms.data.loader.node import Node
from torchms.data.loader.selections import Dataset
from torchms.data.memory import Epoch, MixedDataset

# the output of a dataset without pipeline: every structure of it
EVERY = "all"

# the values of the epoch of a loader, see auto_loader
EPOCHS = get_args(Epoch)


@dataclass(frozen=True)
class DatasetConfig:
    """A dataset of a DataConfig, and the pipeline which selects it.

    Attributes:
        source: Name of a published dataset ("mp-20") or path of an HDF5 file.
        select: The pipeline of selections, written in place in the file. None
            for every structure, the output "all".
        revision: Revision of a published dataset on Hugging Face.
    """

    source: str
    select: Node | None = None
    revision: str | None = None

    def outputs(self) -> list[str]:
        """Names of the outputs of the dataset, without selecting it."""
        if self.select is None:
            return [EVERY]

        return list(self.select.routes())

    def to_mapping(self) -> dict[str, Any]:
        """The dataset as the file has it, without the fields left to default."""
        mapping: dict[str, Any] = {"source": self.source}
        if self.select is not None:
            mapping["select"] = self.select.to_mapping()
        if self.revision is not None:
            mapping["revision"] = self.revision

        return mapping


@dataclass(frozen=True)
class Take:
    """An output of a dataset given to a loader.

    Attributes:
        dataset: Name of a dataset of the DataConfig.
        output: Name of one of its outputs, "all" for a dataset without
            pipeline.
        share: Its share of every batch, see the shares of auto_loader: all
            the datasets of a loader have one, or none.
    """

    dataset: str
    output: str = EVERY
    share: float | int | None = None

    @staticmethod
    def share_of(value: Any, where: str) -> float | int:
        """A share as the file has it: an integer stays a number of structures."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise InvalidConfig(
                f'"{where}" must be a number, found {type(value).__name__}'
            )

        return value

    def to_mapping(self) -> dict[str, Any]:
        """The output as the file has it, without the fields left to default."""
        mapping: dict[str, Any] = {"dataset": self.dataset, "output": self.output}
        if self.share is not None:
            mapping["share"] = self.share

        return mapping


@dataclass(frozen=True)
class LoaderSettings:
    """A loader of a DataConfig: what it takes, and the arguments of auto_loader.

    Attributes:
        batch_size: Number of structures of the batches given.
        datasets: The outputs it takes, one after the other, or in fixed
            shares of every batch when each one has a share.
        shuffle, drop_last, epoch: See auto_loader. The device and the probe
            are the machine's, not the data's: given to make_loaders.
    """

    batch_size: int
    datasets: tuple[Take, ...]
    shuffle: bool = False
    drop_last: bool = False
    epoch: str = "shortest"

    def shares(self) -> tuple[float | int, ...] | None:
        """The share of each dataset, None for datasets one after the other."""
        shares = [take.share for take in self.datasets]
        if all(share is None for share in shares):
            return None

        return tuple(share for share in shares if share is not None)

    def to_mapping(self) -> dict[str, Any]:
        """The loader as the file has it, without the fields left to default."""
        mapping: dict[str, Any] = {}
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.name == "datasets":
                mapping["datasets"] = [take.to_mapping() for take in value]
            elif value != field.default:
                mapping[field.name] = value

        return mapping


@dataclass(frozen=True)
class DataConfig:
    """The data of a training: datasets with their pipelines, and loaders.

    Read from a YAML file by load, written by save: see
    torchms.data.loader.data_config for the file.

    Attributes:
        datasets: The datasets, by a name of yours.
        loaders: The loaders, by name, in the order they are made.

    Examples:
        >>> from torchms.data.loader import Output, Part, Split
        >>> split = Split(Part(Output("train"), 0.8), Part(Output("val"), 0.2))
        >>> config = DataConfig(
        ...     {"mine": DatasetConfig("mine.hdf5", split)},
        ...     {"train": LoaderSettings(128, (Take("mine", "train"),))},
        ... )
        >>> config.to_mapping()["loaders"]["train"]["datasets"]
        [{'dataset': 'mine', 'output': 'train'}]
        >>> DataConfig.from_mapping(config.to_mapping()) == config
        True
    """

    datasets: Mapping[str, DatasetConfig]
    loaders: Mapping[str, LoaderSettings]

    def __post_init__(self):
        self.check()

    def check(self) -> None:
        """Refuse what makes no loader, before a dataset is read.

        Raises:
            InvalidConfig: If there is no loader, if a loader takes no
                dataset, an unknown dataset or an output its pipeline does
                not have, if some of its datasets have a share and others
                not, if its shares make no batch (see MixedDataset.counts_of)
                or if its epoch is unknown.
        """
        if len(self.loaders) == 0:
            raise InvalidConfig('"loaders" must have at least one loader')

        for name, settings in self.loaders.items():
            where = f"loaders.{name}.datasets"
            if len(settings.datasets) == 0:
                raise InvalidConfig(f'"{where}" must have at least one dataset')

            for index, take in enumerate(settings.datasets):
                if take.dataset not in self.datasets:
                    raise InvalidConfig(
                        f'"{where}[{index}].dataset": unknown dataset '
                        f'"{take.dataset}", must be one of {list(self.datasets)}'
                    )
                outputs = self.datasets[take.dataset].outputs()
                if take.output not in outputs:
                    raise InvalidConfig(
                        f'"{where}[{index}].output": the dataset "{take.dataset}" '
                        f'has no output "{take.output}", must be one of {outputs}'
                    )

            given = [take.share is not None for take in settings.datasets]
            if any(given) and not all(given):
                raise InvalidConfig(
                    f'"{where}": every dataset has a share, mixed in fixed shares, '
                    "or none, one after the other"
                )

            shares = settings.shares()
            if shares is not None:
                try:
                    MixedDataset.counts_of(shares, settings.batch_size)
                except ValueError as error:
                    raise InvalidConfig(f'"{where}": {error}') from error

            if settings.epoch not in EPOCHS:
                raise InvalidConfig(
                    f'"loaders.{name}.epoch" must be one of {list(EPOCHS)}, '
                    f'not "{settings.epoch}"'
                )

    @classmethod
    def load(cls, file: str | os.PathLike) -> DataConfig:
        """Read a configuration from a YAML file.

        Loading it imports the modules its pipelines name: load trusted
        files only.

        Raises:
            InvalidConfig: If the file is not a configuration, with the path
                of what is wrong in it.
        """
        with open(file, "r", encoding="utf-8") as source:
            return cls.from_mapping(yaml.safe_load(source))

    def save(self, file: str | os.PathLike) -> None:
        """Write the configuration to a YAML file, read back by load."""
        temporary = f"{os.fspath(file)}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as output:
            yaml.safe_dump(self.to_mapping(), output, sort_keys=False)
        os.replace(temporary, file)

    def to_mapping(self) -> dict[str, Any]:
        """The configuration as YAML writes it."""
        return {
            "datasets": {
                name: dataset.to_mapping() for name, dataset in self.datasets.items()
            },
            "loaders": {
                name: settings.to_mapping() for name, settings in self.loaders.items()
            },
        }

    @classmethod
    def from_mapping(cls, value: Any) -> DataConfig:
        """A configuration from what YAML reads, see to_mapping.

        Raises:
            InvalidConfig: If a field is unknown, missing or of another type,
                with its path in the file.
        """
        if not isinstance(value, Mapping):
            raise InvalidConfig("the configuration must be a section")

        unknown = sorted(set(value) - {"datasets", "loaders"})
        if unknown:
            raise InvalidConfig(f"unknown fields {unknown} in the configuration")
        missing = sorted({"datasets", "loaders"} - set(value))
        if missing:
            raise InvalidConfig(f"missing fields {missing} in the configuration")

        datasets = DataConfig.names_of(value["datasets"], "datasets")
        loaders = DataConfig.names_of(value["loaders"], "loaders")

        return cls(
            {
                name: DataConfig.fields_of(
                    DatasetConfig,
                    given,
                    f"datasets.{name}",
                    {"select": Node.from_mapping},
                )
                for name, given in datasets.items()
            },
            {
                name: DataConfig.fields_of(
                    LoaderSettings,
                    given,
                    f"loaders.{name}",
                    {"datasets": DataConfig.takes_of},
                )
                for name, given in loaders.items()
            },
        )

    @staticmethod
    def names_of(value: Any, where: str) -> Mapping[str, Any]:
        """A section of names: a mapping whose keys are strings."""
        if not isinstance(value, Mapping) or not all(
            isinstance(key, str) for key in value
        ):
            raise InvalidConfig(f'"{where}" must be a mapping of names')

        return value

    @staticmethod
    def takes_of(value: Any, where: str) -> tuple[Take, ...]:
        """The datasets of a loader: a list of outputs, each a Take."""
        if not isinstance(value, list):
            raise InvalidConfig(f'"{where}" must be a list')

        return tuple(
            DataConfig.fields_of(
                Take, given, f"{where}[{index}]", {"share": Take.share_of}
            )
            for index, given in enumerate(value)
        )

    @staticmethod
    def fields_of(
        kind: type, value: Any, where: str, readers: Mapping[str, Any]
    ) -> Any:
        """A dataclass from a section, each field read by _build or by its reader.

        Args:
            kind: The dataclass.
            value: The section read from the file.
            where: Its path in the file, for the errors.
            readers: For the fields _build does not read, a function of the
                value and of its path.

        Raises:
            InvalidConfig: If a field is unknown, missing or of another type.
        """
        if not isinstance(value, Mapping):
            raise InvalidConfig(f'"{where}" must be a section')

        fields = {field.name: field for field in dataclasses.fields(kind)}
        unknown = sorted(set(value) - set(fields))
        if unknown:
            raise InvalidConfig(f'unknown fields {unknown} in "{where}"')

        missing = sorted(
            name
            for name, field in fields.items()
            if name not in value and field.default is dataclasses.MISSING
        )
        if missing:
            raise InvalidConfig(f'missing fields {missing} in "{where}"')

        hints = get_type_hints(kind)
        read = {}
        for name, given in value.items():
            path = f"{where}.{name}"
            if name in readers:
                read[name] = None if given is None else readers[name](given, path)
            else:
                read[name] = _build(hints[name], given, path)

        return kind(**read)

    def make_loaders(
        self,
        *,
        transform: Transform | None = None,
        augment: Transform | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        probe: bool = True,
    ) -> dict[str, AutoLoader]:
        """The loaders of the configuration, by name, made in their order.

        Each dataset used is opened and selected once, by load_dataset: its
        selections are kept as by dataset.select. Then each loader is made by
        auto_loader, which decides where its datasets live from the memory
        free: the first loader, training, is placed first.

        Args:
            transform: Transform building the graphs, given to every loader.
            augment: Augmentations, given to every loader.
            generator: Random number generator of the order of the structures.
            device: Device of the batches, the GPU by default if there is one.
            probe: See auto_loader.

        Returns:
            The loaders, by the names of the file.
        """
        selected: dict[str, Any] = {}

        def output(take: Take) -> Dataset:
            if take.dataset not in selected:
                dataset = self.datasets[take.dataset]
                hub = {} if dataset.revision is None else {"revision": dataset.revision}
                if dataset.select is None:
                    selected[take.dataset] = {
                        EVERY: load_dataset(dataset.source, **hub)
                    }
                else:
                    selected[take.dataset] = load_dataset(
                        dataset.source, select=dataset.select, **hub
                    )

            return selected[take.dataset][take.output]

        return {
            name: auto_loader(
                *(output(take) for take in settings.datasets),
                batch_size=settings.batch_size,
                shares=settings.shares(),
                transform=transform,
                augment=augment,
                shuffle=settings.shuffle,
                drop_last=settings.drop_last,
                epoch=settings.epoch,  # type: ignore[arg-type]  # checked
                generator=generator,
                device=device,
                probe=probe,
            )
            for name, settings in self.loaders.items()
        }
