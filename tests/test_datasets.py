"""Tests for the aliases of the published datasets."""

import sys
import types

import pytest

from torchms.data import HDF5Dataset, Structures
from torchms.data.datasets import (
    DATASETS,
    available_datasets,
    dataset_url,
    load_dataset,
    resolve,
)


def test_available_datasets():
    assert available_datasets() == [
        "alex-mp-20",
        "carbon-24",
        "core-mof",
        "core-mof-2024",
        "lematerial",
        "materials-project",
        "mp-20",
        "mpts-52",
        "oqmd",
        "perov-5",
        "qm9",
        "qmof",
        "zinc250k",
    ]
    assert set(DATASETS) == set(available_datasets())


@pytest.mark.parametrize(
    "name,expected",
    [
        ("mp-20", "materials-toolkits/mp-20"),
        ("MP_20", "materials-toolkits/mp-20"),
        ("mp-20/all", "materials-toolkits/mp-20"),
        ("perov_5", "materials-toolkits/perov-5"),
        ("materials-project", "materials-toolkits/materials-project"),
        ("oqmd", "materials-toolkits/oqmd"),
        ("QMOF", "materials-toolkits/qmof"),
        ("core_mof", "materials-toolkits/core-mof"),
        ("core-mof-2024", "materials-toolkits/core-mof-2024"),
    ],
)
def test_resolve(name, expected):
    assert resolve(name) == (expected, "all.hdf5")


@pytest.mark.parametrize(
    "name,pipeline",
    [
        (
            "mp-20/train",
            'StandardSplit(Output("train"), Output("val"), Output("test"))',
        ),
        ("alex-mp-20/val", 'StandardSplit(Output("train"), Output("val"))'),
        ("lematerial/unique", 'Unique(Output("unique"))'),
        ("oqmd/unique", 'Unique(Output("unique"))'),
        ("core-mof/fsr", 'CoreMofVariant(Output("fsr"), "fsr")'),
        ("core-mof-2024/ncr", 'CoreMofVariant(Output("ncr"), "ncr")'),
    ],
)
def test_a_published_file_writes_its_pipeline(name, pipeline):
    key = name.partition("/")[0]
    with pytest.raises(KeyError) as raised:
        resolve(name)

    file = name.partition("/")[2]
    assert f'load_dataset("{key}", select={pipeline})["{file}"]' in str(raised.value)


def test_the_pipelines_of_the_registry_run():
    # pylint: disable=import-outside-toplevel
    import torchms.data as data
    import torchms.data.loader as selection

    names = {**vars(data), **vars(selection)}
    for alias in DATASETS.values():
        # what gives the files back with its files, or neither
        assert (len(alias.files) > 0) == (alias.given_by != "")
        if alias.given_by == "CoreMofVariant":
            assert set(alias.files) <= set(selection.CoreMofVariant.VARIANTS)
        for file in alias.files:
            # the pipeline written in the error is one which can be built
            node = eval(alias.pipeline(file), names)  # pylint: disable=eval-used
            assert file in node.routes()

    assert DATASETS["mp-20"].files == ("train", "val", "test")
    assert DATASETS["alex-mp-20"].files == ("train", "val")


def test_resolve_errors():
    with pytest.raises(KeyError, match="unknown dataset"):
        resolve("mp-21")
    with pytest.raises(KeyError, match='it has no "unique"'):
        resolve("mp-20/unique")


def test_dataset_url():
    assert dataset_url("mp-20") == (
        "https://huggingface.co/datasets/materials-toolkits/mp-20/resolve/main/all.hdf5"
    )
    assert dataset_url("oqmd", revision="abc123").endswith(
        "/oqmd/resolve/abc123/all.hdf5"
    )


def test_load_dataset(tmp_path, monkeypatch):
    hdf5_path = tmp_path / "test.hdf5"
    HDF5Dataset.from_structures(hdf5_path, [Structures.diamond()])
    calls = []

    def hf_hub_download(repo_id, filename, repo_type=None, **kwargs):
        calls.append((repo_id, filename, repo_type, kwargs))
        return str(hdf5_path)

    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    dataset = load_dataset("mp-20")
    assert isinstance(dataset, HDF5Dataset) and len(dataset) == 1

    other = load_dataset("oqmd", revision="abc123")
    assert other.transform is None and len(other) == 1

    with pytest.raises(TypeError):
        load_dataset("oqmd", transform=lambda structures: structures)

    assert calls == [
        ("materials-toolkits/mp-20", "all.hdf5", "dataset", {}),
        ("materials-toolkits/oqmd", "all.hdf5", "dataset", {"revision": "abc123"}),
    ]
