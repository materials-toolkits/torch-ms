"""Reading of archives of torch.package without importing their classes.

The archives are written here by torch.package, as nequip writes its models.
"""

import pickle

import pytest
import torch
from torch import package

from torchms.models.estimator.reader import (
    Placeholder,
    module_tensors,
    package_member,
    read_package,
)

# torch.package itself pickles typed storages
pytestmark = pytest.mark.filterwarnings("ignore:TypedStorage is deprecated")


class Pair(tuple):
    """A subclass of tuple, which a pickle creates without calling __init__."""


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.register_buffer("scale", torch.tensor([2.5, 1.5], dtype=torch.float64))
        self.register_buffer("temporary", torch.zeros(2), persistent=False)
        self.pair = Pair((4, "x"))
        self.cutoff = 6.0


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block(), Block()])
        self.empty = torch.nn.Parameter(torch.zeros(0))


def write(path, obj, name="model.pkl") -> None:
    with package.PackageExporter(path) as exporter:
        exporter.intern("test_reader")
        exporter.extern(["torch.**", "pytest", "torchms.**"])
        exporter.save_pickle("model", name, obj)
        exporter.save_text("model", "metadata.txt", "versions:\n  torch: 2\n")


def test_read_package_gives_the_tensors(tmp_path):
    model = Model()
    write(tmp_path / "model.zip", model)

    read = read_package(tmp_path / "model.zip", "model/model.pkl")
    tensors, modules = module_tensors(read)

    expected = model.state_dict()
    assert set(tensors) == set(expected)
    for name, tensor in expected.items():
        assert torch.equal(tensors[name], tensor), name
        assert tensors[name].dtype == tensor.dtype, name

    # the classes are placeholders, with their attributes
    assert all(isinstance(module, Placeholder) for module in modules.values())
    assert modules["blocks.1"].path.endswith("test_reader.Block")
    assert modules["blocks.1"].attributes()["cutoff"] == 6.0
    # a subclass of tuple keeps its items
    assert modules["blocks.0"].attributes()["pair"].args == ((4, "x"),)


def test_package_member(tmp_path):
    write(tmp_path / "model.zip", Model())

    assert package_member(tmp_path / "model.zip", "model/metadata.txt").startswith(
        b"versions"
    )
    with pytest.raises(pickle.UnpicklingError, match="no model/other"):
        package_member(tmp_path / "model.zip", "model/other")


class Malicious:
    """Object whose unpickling runs a function, as a file from the internet could."""

    def __reduce__(self):
        return (exec, ("raise SystemExit('executed')",))


def test_read_package_does_not_execute_the_file(tmp_path):
    write(tmp_path / "malicious.zip", Malicious())

    # imported as usual, the package runs the function
    with pytest.raises(SystemExit, match="executed"):
        package.PackageImporter(tmp_path / "malicious.zip").load_pickle(
            "model", "model.pkl"
        )

    # here the function is a placeholder which is never called
    read = read_package(tmp_path / "malicious.zip", "model/model.pkl")
    assert isinstance(read, Placeholder)
    with pytest.raises(pickle.UnpicklingError, match="not a pickled torch module"):
        module_tensors(read)


def test_read_package_rejects_other_files(tmp_path):
    torch.save(Model().state_dict(), tmp_path / "state.pt")

    with pytest.raises(pickle.UnpicklingError, match="no model/model.pkl"):
        read_package(tmp_path / "state.pt", "model/model.pkl")
