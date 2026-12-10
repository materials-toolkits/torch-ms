"""Data structures for crystal generation."""

from .batching import Structures
from .cif import CifDataset, parse_cif
from .datasets import available_datasets, dataset_url, load_dataset
from .filters import Filter
from .hdf5 import HDF5Dataset
from .loader import (
    AutoLoader,
    DataConfig,
    Hardware,
    LoaderConfig,
    OnDevice,
    auto_loader,
    detect_hardware,
)
from .memory import InMemoryDataset
from .vasp import VaspDataset, parse_poscar

__all__ = [
    "AutoLoader",
    "DataConfig",
    "Hardware",
    "LoaderConfig",
    "auto_loader",
    "detect_hardware",
    "Structures",
    "CifDataset",
    "Filter",
    "HDF5Dataset",
    "InMemoryDataset",
    "OnDevice",
    "VaspDataset",
    "available_datasets",
    "dataset_url",
    "load_dataset",
    "parse_cif",
    "parse_poscar",
]
