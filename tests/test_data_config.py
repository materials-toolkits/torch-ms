"""DataConfig: the datasets, their pipelines and the loaders of a training in one file."""

import dataclasses
import textwrap

import pytest
import torch

from torchms.config import InvalidConfig
from torchms.data import Filter, HDF5Dataset, Structures, auto_loader, load_dataset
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
        config = DataConfig(
            {"crystals": DatasetConfig(files[0], pipeline)},
            {"train": LoaderSettings(4, (Take("crystals", "train", 4),), shuffle=True)},
        )
        config.save(tmp_path / "config.yaml")

        assert DataConfig.load(tmp_path / "config.yaml") == config
        assert Node.from_mapping(config.to_mapping()["datasets"]["crystals"]["select"])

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

    def test_the_transform_is_given_to_every_loader(self, tmp_path, files):
        def mark(structures):
            properties = {"number": -structures.properties["number"]}
            return dataclasses.replace(structures, properties=properties)

        config = DataConfig.load(write(tmp_path, files, TRAIN_VAL))
        loaders = config.make_loaders(transform=mark)

        assert all(n <= 0 for loader in loaders.values() for n in every(loader))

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
