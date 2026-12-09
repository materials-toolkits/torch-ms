"""DataConfig: the datasets, their pipelines and the loaders of a training in one file."""

import dataclasses
import textwrap
from pathlib import Path

import pytest
import torch

from torchms.config import InvalidConfig
from torchms.data import Filter, HDF5Dataset, Structures, auto_loader, load_dataset
from torchms.data.augmentation import Compose, LatticeRotation, Supercell
from torchms.graph.transforms import AddRadiusGraph, AddTriplets
from torchms.models.m3gnet import M3GNet
from torchms.data.loader import (
    DataConfig,
    DatasetConfig,
    Keep,
    LoaderSettings,
    Node,
    Output,
    Part,
    Split,
    Take,
)

N = 40


def numbers(structures: Structures) -> list[int]:
    return structures.properties["number"].long().tolist()


def every(loader) -> list[int]:
    return sorted(n for batch in loader for n in numbers(batch))


def split() -> Split:
    return Split(Part(Output("train"), 0.75), Part(Output("val"), 0.25), seed=0)


@pytest.fixture
def files(tmp_path) -> tuple[str, str]:
    """A file of N crystals numbered 0 to N, one of N molecules from 100."""
    paths = []
    for name, structure, first in (
        ("crystals", Structures.diamond(), 0),
        ("molecules", Structures.water(), 100),
    ):
        batch = Structures.collate([structure] * N)
        batch = dataclasses.replace(
            batch,
            properties={"number": torch.arange(first, first + N, dtype=torch.float32)},
        )
        paths.append(str(tmp_path / f"{name}.hdf5"))
        HDF5Dataset.from_structures(paths[-1], batch)

    return paths[0], paths[1]


def write(tmp_path, files, loaders: str) -> str:
    """A file of configuration of the two datasets, with the loaders given."""
    crystals, molecules = files
    text = textwrap.dedent(f"""\
        datasets:
          crystals:
            source: {crystals}
            select:
              torchms.data.loader.Split:
                seed: 0
                parts:
                  - {{node: train, fraction: 0.75}}
                  - {{node: val, fraction: 0.25}}
          molecules:
            source: {molecules}
        """) + textwrap.dedent(loaders)
    path = tmp_path / "train.yaml"
    path.write_text(text)

    return str(path)


TRAIN_VAL = """\
loaders:
  train:
    batch_size: 8
    datasets:
      - {dataset: crystals, output: train, share: 0.5}
      - {dataset: molecules, share: 0.5}
  val:
    batch_size: 16
    datasets:
      - {dataset: crystals, output: val}
"""


class TestRead:
    def test_the_file(self, tmp_path, files):
        config = DataConfig.load(write(tmp_path, files, TRAIN_VAL))

        assert config.datasets["crystals"].select == split()
        assert config.datasets["molecules"] == DatasetConfig(files[1])
        assert config.loaders["train"] == LoaderSettings(
            8, (Take("crystals", "train", 0.5), Take("molecules", "all", 0.5))
        )
        assert list(config.loaders) == ["train", "val"]

    def test_saved_then_read(self, tmp_path, files):
        config = DataConfig.load(write(tmp_path, files, TRAIN_VAL))
        config.save(tmp_path / "again.yaml")

        assert DataConfig.load(tmp_path / "again.yaml") == config

    def test_built_in_python(self, tmp_path, files):
        pipeline = Keep(split(), Filter(max_atoms=8))
        train = LoaderSettings(
            4,
            (Take("crystals", "train", 4),),
            transform=Compose([AddRadiusGraph(5.0, self_images=True), AddTriplets()]),
            augment=LatticeRotation(proper=True),
            shuffle=True,
        )
        config = DataConfig(
            {"crystals": DatasetConfig(files[0], pipeline)}, {"train": train}
        )
        config.save(tmp_path / "config.yaml")

        assert DataConfig.load(tmp_path / "config.yaml") == config
        assert Node.from_mapping(config.to_mapping()["datasets"]["crystals"]["select"])

    def test_a_model_transform_is_written_as_its_dataclasses(self, tmp_path, files):
        settings = LoaderSettings(
            4, (Take("crystals", "train"),), transform=M3GNet.transform()
        )
        config = DataConfig(
            {"crystals": DatasetConfig(files[0], split())}, {"t": settings}
        )
        config.save(tmp_path / "config.yaml")

        assert DataConfig.load(tmp_path / "config.yaml") == config

    def test_a_function_cannot_be_written(self, files):
        settings = LoaderSettings(4, (Take("crystals", "train"),), transform=print)
        config = DataConfig(
            {"crystals": DatasetConfig(files[0], split())}, {"t": settings}
        )

        with pytest.raises(ValueError, match="not a dataclass"):
            config.to_mapping()

    def test_an_integer_share_stays_one(self, tmp_path, files):
        loaders = """\
            loaders:
              train:
                batch_size: 8
                datasets:
                  - {dataset: crystals, output: train, share: 6}
                  - {dataset: molecules, share: 2}
            """
        config = DataConfig.load(write(tmp_path, files, loaders))

        assert config.loaders["train"].shares() == (6, 2)
        assert all(isinstance(share, int) for share in config.loaders["train"].shares())


class TestLoaders:
    def test_the_same_as_the_calls(self, tmp_path, files):
        config = DataConfig.load(write(tmp_path, files, TRAIN_VAL))
        loaders = config.make_loaders()

        outputs = load_dataset(files[0], select=split())
        train = auto_loader(outputs["train"], files[1], batch_size=8, shares=(0.5, 0.5))
        val = auto_loader(outputs["val"], batch_size=16)

        assert list(loaders) == ["train", "val"]
        assert every(loaders["train"]) == every(train)
        assert every(loaders["val"]) == every(val) == outputs.indices("val").tolist()
        for batch in loaders["train"]:
            assert batch.source.tolist() == [0] * 4 + [1] * 4

    def test_one_after_the_other(self, tmp_path, files):
        loaders = """\
            loaders:
              all:
                batch_size: 16
                datasets:
                  - {dataset: crystals, output: train}
                  - {dataset: molecules}
            """
        loader = DataConfig.load(write(tmp_path, files, loaders)).make_loaders()["all"]

        expected = load_dataset(files[0], select=split()).indices("train").tolist()
        assert every(loader) == expected + list(range(100, 100 + N))

    def test_the_transform_and_the_augmentations_of_each_loader(self, tmp_path, files):
        loaders = """\
            loaders:
              train:
                batch_size: 8
                datasets:
                  - {dataset: crystals, output: train}
                augment:
                  - torchms.data.augmentation.Supercell: {max_repeat: 2}
                  - torchms.data.augmentation.LatticeRotation: {}
                transform:
                  torchms.graph.transforms.AddRadiusGraph: {radius: 3.0}
              val:
                batch_size: 8
                datasets:
                  - {dataset: crystals, output: val}
            """
        config = DataConfig.load(write(tmp_path, files, loaders))
        made = config.make_loaders(probe=False)

        assert config.loaders["train"].augment == Compose(
            [Supercell(max_repeat=2), LatticeRotation()]
        )
        assert config.loaders["train"].transform == AddRadiusGraph(3.0)
        assert all(batch.graph is not None for batch in made["train"])
        assert all(batch.graph is None for batch in made["val"])
        assert every(made["train"]) == every(
            auto_loader(
                load_dataset(files[0], select=split())["train"],
                batch_size=8,
                augment=Compose([Supercell(max_repeat=2), LatticeRotation()]),
                transform=AddRadiusGraph(3.0),
                probe=False,
            )
        )

    def test_each_dataset_is_selected_once(self, tmp_path, files, monkeypatch):
        calls = []
        selections = Node.selections

        def counted(self, *args, **kwargs):
            calls.append(type(self).__name__)
            return selections(self, *args, **kwargs)

        monkeypatch.setattr(Node, "selections", counted)
        DataConfig.load(write(tmp_path, files, TRAIN_VAL)).make_loaders()

        assert calls == ["Split"]


class TestErrors:
    @pytest.mark.parametrize(
        "loaders, message",
        [
            (
                "loaders:\n  train: {batch_size: 8, datasets: [{dataset: nothing}]}\n",
                r'"loaders.train.datasets\[0\].dataset": unknown dataset "nothing"',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: "
                "[{dataset: crystals, output: test}]}\n",
                r'"loaders.train.datasets\[0\].output": .* no output "test"',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: "
                "[{dataset: crystals, output: train, share: 0.5}, {dataset: molecules}]}\n",
                r'"loaders.train.datasets": every dataset has a share',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: "
                "[{dataset: crystals, output: train, share: 0.5}, "
                "{dataset: molecules, share: 0.4}]}\n",
                r'"loaders.train.datasets": .* sum to 1',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: "
                "[{dataset: molecules, share: yes}]}\n",
                r'"loaders.train.datasets\[0\].share" must be a number',
            ),
            (
                "loaders:\n  train: {datasets: [{dataset: molecules}]}\n",
                r"missing fields \['batch_size'\] in \"loaders.train\"",
            ),
            (
                "loaders:\n  train: {batch_size: 8, sizes: 3, datasets: "
                "[{dataset: molecules}]}\n",
                r"unknown fields \['sizes'\] in \"loaders.train\"",
            ),
            (
                "loaders:\n  train: {batch_size: 8, epoch: never, datasets: "
                "[{dataset: molecules}]}\n",
                r'"loaders.train.epoch" must be one of',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: []}\n",
                r'"loaders.train.datasets" must have at least one dataset',
            ),
            ("loaders: {}\n", "at least one loader"),
            (
                "loaders:\n  train: {batch_size: 8, datasets: [{dataset: molecules}], "
                "transform: {torchms.graph.transforms.AddRadiusGraph: {radius: big}}}\n",
                r'"loaders.train.transform.radius" must be float',
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: [{dataset: molecules}], "
                "augment: [{torchms.data.augmentation.LatticeRotation: {angle: 1}}]}\n",
                r"unknown fields \['angle'\] in \"loaders.train.augment\[0\]\"",
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: [{dataset: molecules}], "
                "transform: {torchms.data.augmentation.Compose: {transforms: []}}}\n",
                "write the transforms of a Compose as a list",
            ),
            (
                "loaders:\n  train: {batch_size: 8, datasets: [{dataset: molecules}], "
                "transform: {torchms.data.load_dataset: {}}}\n",
                r'"loaders.train.transform": torchms.data.load_dataset is not a class',
            ),
        ],
    )
    def test_the_path_of_what_is_wrong(self, tmp_path, files, loaders, message):
        with pytest.raises(InvalidConfig, match=message):
            DataConfig.load(write(tmp_path, files, loaders))

    def test_a_wrong_pipeline(self, tmp_path, files):
        path = tmp_path / "train.yaml"
        path.write_text(
            f"datasets:\n  crystals:\n    source: {files[0]}\n"
            "    select: {torchms.data.loader.Split: {seeds: 0}}\n"
            "loaders:\n  train: {batch_size: 8, datasets: [{dataset: crystals}]}\n"
        )

        with pytest.raises(InvalidConfig, match="datasets.crystals.select"):
            DataConfig.load(path)

    def test_an_unknown_section(self, tmp_path, files):
        path = tmp_path / "train.yaml"
        path.write_text("datasets: {}\nloaders: {}\nmodels: {}\n")

        with pytest.raises(InvalidConfig, match=r"unknown fields \['models'\]"):
            DataConfig.load(path)


class TestSection:
    """The configuration as a section of a file of hyperparameters."""

    @staticmethod
    def hyperparameters(tmp_path, files, loaders: str = TRAIN_VAL) -> str:
        data = Path(write(tmp_path, files, loaders)).read_text()
        text = "model: {hidden: 64}\noptimizer: {lr: 0.001}\ntraining:\n  data:\n"
        text += textwrap.indent(data, "    ")
        path = tmp_path / "hyperparameters.yaml"
        path.write_text(text)

        return str(path)

    def test_the_same_as_its_own_file(self, tmp_path, files):
        path = self.hyperparameters(tmp_path, files)

        assert DataConfig.load(path, section="training.data") == DataConfig.load(
            write(tmp_path, files, TRAIN_VAL)
        )

    def test_the_errors_have_the_section(self, tmp_path, files):
        typo = TRAIN_VAL.replace("output: val", "outpt: val")
        with pytest.raises(
            InvalidConfig,
            match=r"unknown fields \['outpt'\] in \"training.data.loaders.val.datasets\[0\]\"",
        ):
            DataConfig.load(
                self.hyperparameters(tmp_path, files, typo), "training.data"
            )

        unknown = TRAIN_VAL.replace("output: val", "output: tset")
        with pytest.raises(
            InvalidConfig,
            match=r'"training.data.loaders.val.datasets\[0\].output": .* "tset"',
        ):
            DataConfig.load(
                self.hyperparameters(tmp_path, files, unknown), "training.data"
            )

    def test_a_missing_section(self, tmp_path, files):
        path = self.hyperparameters(tmp_path, files)

        with pytest.raises(InvalidConfig, match='"data" is not in training'):
            DataConfig.load(path, section="training.data.data")
        with pytest.raises(InvalidConfig, match='"loader" is not in the file'):
            DataConfig.load(path, section="loader")

    def test_the_whole_file_is_not_a_configuration(self, tmp_path, files):
        with pytest.raises(InvalidConfig, match=r"unknown fields \['model'"):
            DataConfig.load(self.hyperparameters(tmp_path, files))
