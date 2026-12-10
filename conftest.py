"""Configuration of the tests, and of the examples of the documentation.

`--full` also runs the tests marked full, the long ones: the tests of the
diffusion models which compare every recorded step of a sampling with the
original, and the statistics of the barostat.

`uv run poe docs-test` runs the Python blocks of the pages of docs/. A block is
a test of its own: it runs alone, in a directory with the placeholder files
below, and with the names of DOCS_GLOBALS already imported.

In a page, the first line of a block says how it is run:

* "```python": the block runs alone;
* "```{.python continuation}": it runs after the blocks before it, with what
  they define;
* "```{.python notest}": it is not run. For a block which needs the network or a
  GPU, a block which depends on one of them, or a fragment which is not a
  complete example.
"""

import shutil
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torchms.data import (
    DataConfig,
    Filter,
    HDF5Dataset,
    InMemoryDataset,
    Structures,
    auto_loader,
    load_dataset,
    parse_cif,
)
from torchms.data.augmentation import Compose
from torchms.graph.cutoff import cutoff
from torchms.graph.sparse import scatter
from torchms.graph.transforms import (
    AddAtomicRadiusGraph,
    AddLineGraph,
    AddQuadruplets,
    AddRadiusGraph,
    AddTriplets,
    KeepNearestNeighbors,
)

ROOT = Path(__file__).parent

# names a block of the documentation can use without importing them
DOCS_GLOBALS = {
    "torch": torch,
    "F": F,
    "DataLoader": DataLoader,
    "Structures": Structures,
    "HDF5Dataset": HDF5Dataset,
    "InMemoryDataset": InMemoryDataset,
    "Filter": Filter,
    "DataConfig": DataConfig,
    "load_dataset": load_dataset,
    "auto_loader": auto_loader,
    "parse_cif": parse_cif,
    "Compose": Compose,
    "AddRadiusGraph": AddRadiusGraph,
    "AddAtomicRadiusGraph": AddAtomicRadiusGraph,
    "AddLineGraph": AddLineGraph,
    "AddTriplets": AddTriplets,
    "AddQuadruplets": AddQuadruplets,
    "KeepNearestNeighbors": KeepNearestNeighbors,
    "cutoff": cutoff,
    "scatter": scatter,
}

# files the examples read, as they name them: a few structures in each
PLACEHOLDER_HDF5 = (
    "my_structures.hdf5",
    "structures.hdf5",
    "datasets/zinc20_3d/small.hdf5",
)
# a file of molecules only, next to the ones above: a second dataset
PLACEHOLDER_MOLECULES = "my_molecules.hdf5"
PLACEHOLDER_CIF = ("file.cif", "structures.cif")

# folders of files the examples read: CIF files, and a calculation of VASP per folder
PLACEHOLDER_CIF_FOLDER = "cifs"
PLACEHOLDER_VASP_FOLDER = "calculations"
POSCAR = """NaCl, rocksalt
{scaling}
  0.0 0.5 0.5
  0.5 0.0 0.5
  0.5 0.5 0.0
Na Cl
1 1
Direct
0 0 0
0.5 0.5 0.5
"""

# the scripts which run the original codes, in their own environments: they
# import packages torchms does not depend on (alignn, matgl, mace...)
collect_ignore = ["tests/references"]


def pytest_addoption(parser):
    parser.addoption(
        "--full",
        action="store_true",
        help="also run the long tests (marked full): every recorded step of the "
        "samplings of the diffusion models, the statistics of the barostat",
    )


def pytest_collection_modifyitems(config, items):
    """Skip the tests marked full, unless pytest is given --full."""
    if config.getoption("--full"):
        return

    skip = pytest.mark.skip(reason="long test: run with --full")
    for item in items:
        if item.get_closest_marker("full") is not None:
            item.add_marker(skip)


def pytest_markdown_docs_globals():
    """Names defined in every block of the documentation."""
    return dict(DOCS_GLOBALS)


@pytest.fixture(scope="session")
def docs_files(tmp_path_factory) -> Path:
    """Directory with the files read by the examples of the documentation."""
    directory = tmp_path_factory.mktemp("docs")
    structures = [Structures.diamond(), Structures.zincblende(), Structures.water()]

    for name in PLACEHOLDER_HDF5:
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        HDF5Dataset.from_structures(directory / name, structures)
    HDF5Dataset.from_structures(
        directory / PLACEHOLDER_MOLECULES, [Structures.water()] * 4
    )

    for name in PLACEHOLDER_CIF:
        shutil.copy(ROOT / "tests" / "cif" / "triclinic1.cif", directory / name)

    (directory / PLACEHOLDER_CIF_FOLDER).mkdir()
    for name in ("triclinic1", "triclinic2", "triclinic3", "diamond", "halite"):
        source = ROOT / "tests" / "cif" / f"{name}.cif"
        shutil.copy(source, directory / PLACEHOLDER_CIF_FOLDER / source.name)

    for index, scaling in enumerate(("5.50", "5.64", "5.80")):
        calculation = directory / PLACEHOLDER_VASP_FOLDER / f"nacl-{index}"
        calculation.mkdir(parents=True)
        (calculation / "CONTCAR").write_text(POSCAR.format(scaling=scaling))

    return directory


@pytest.fixture(autouse=True)
def docs_directory(request, monkeypatch):
    """Run a block of the documentation in a copy of the placeholder files."""
    if request.node.get_closest_marker("markdown-docs") is None:
        return

    directory = request.getfixturevalue("docs_files")
    work = request.getfixturevalue("tmp_path")
    shutil.copytree(directory, work, dirs_exist_ok=True)
    monkeypatch.chdir(work)
    # the selections kept in the cache of torchms, of several files for instance
    monkeypatch.setenv("TORCHMS_CACHE", str(work / "cache"))
