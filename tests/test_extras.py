"""The errors raised when an optional dependency of torchms is not installed."""

import importlib
import sys

import pytest

from helpers.lennard_jones import LennardJones
from torchms.data.hdf5 import HDF5Dataset
from torchms.extras import MissingExtraError, import_extra
from torchms.models.estimator import EnergyEstimator


def uninstalled(monkeypatch: pytest.MonkeyPatch, package: str) -> None:
    """Import of package fails, as if it were not installed."""
    monkeypatch.setitem(sys.modules, package, None)


def test_calculator_without_ase(monkeypatch: pytest.MonkeyPatch) -> None:
    uninstalled(monkeypatch, "ase")
    monkeypatch.delitem(sys.modules, "torchms.simulation.calculator", raising=False)

    with pytest.raises(MissingExtraError) as error:
        importlib.import_module("torchms.simulation.calculator")

    message = str(error.value)
    assert "torchms.simulation.calculator" in message
    assert '"torchms[ase] @ git+' in message
    assert "uv sync --extra ase" in message
    assert "torchms.simulation.relax" in message
    assert error.value.name == "ase"
    # the failed import stays in the traceback
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_from_hub_without_huggingface_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    uninstalled(monkeypatch, "huggingface_hub")

    with pytest.raises(MissingExtraError, match=r"torchms\[hub\]") as error:
        HDF5Dataset.from_hub("user/dataset", "test.hdf5")

    assert 'HDF5Dataset("file.hdf5")' in str(error.value)


def test_from_lematerial_without_huggingface_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uninstalled(monkeypatch, "huggingface_hub")
    model = LennardJones()
    # weights with a correction, so that the download is reached
    model.weights = "orb-v3-conservative-inf-mpa"

    with pytest.raises(MissingExtraError, match=r"torchms\[hub\]") as error:
        EnergyEstimator.from_lematerial(model)

    assert "EnergyEstimator.from_files" in str(error.value)


def test_still_a_module_not_found_error() -> None:
    # code which catches the error of the import keeps working
    assert issubclass(MissingExtraError, ModuleNotFoundError)


def test_missing_dependency_of_the_extra_is_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the package is installed but cannot import one of its own dependencies:
    # the error of the import is kept, installing the extra would not fix it
    def broken(name: str) -> None:
        raise ModuleNotFoundError("No module named 'requests'", name="requests")

    monkeypatch.setattr(importlib, "import_module", broken)

    with pytest.raises(ModuleNotFoundError) as error:
        import_extra("huggingface_hub", "hub", "the download")

    assert not isinstance(error.value, MissingExtraError)
    assert error.value.name == "requests"
