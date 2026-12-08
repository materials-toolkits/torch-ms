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
    "name,node",
    [
        ("mp-20/train", "StandardSplit"),
        ("alex-mp-20/val", "StandardSplit"),
        ("lematerial/unique", "Unique"),
        ("oqmd/unique", "Unique"),
        ("core-mof/fsr", "CoreMofVariant"),
        ("core-mof-2024/ncr", "CoreMofVariant"),
    ],
)
def test_a_published_file_names_its_node(name, node):
    with pytest.raises(KeyError, match=f"given by the node {node}"):
        resolve(name)


def test_the_nodes_and_files_of_the_registry():
    import torchms.data.selection as selection  # pylint: disable=import-outside-toplevel

    for alias in DATASETS.values():
        # a node with its files, or neither
        assert (len(alias.files) > 0) == (alias.node != "")
        if alias.node != "":
            assert hasattr(selection, alias.node)
        if alias.node == "CoreMofVariant":
            assert set(alias.files) <= set(selection.CoreMofVariant.VARIANTS)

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

    def double(structures):
        structures.z = structures.z * 2
        return structures

    transformed = load_dataset("oqmd", transform=double, revision="abc123")
    assert transformed[0].z.tolist() == [12] * 8

    assert calls == [
        ("materials-toolkits/mp-20", "all.hdf5", "dataset", {}),
        ("materials-toolkits/oqmd", "all.hdf5", "dataset", {"revision": "abc123"}),
    ]
