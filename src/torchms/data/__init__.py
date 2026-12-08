"""Data structures for crystal generation."""

from .batching import Structures
from .cif import CifDataset, parse_cif
from .datasets import available_datasets, dataset_url, load_dataset
from .filters import Filter
from .hdf5 import HDF5Dataset
from .loader import (
    AutoLoader,
    Hardware,
    LoaderConfig,
    LoaderSet,
    OnDevice,
    Source,
    auto_config,
    auto_loader,
    detect_hardware,
)
from .memory import InMemoryDataset, MixedDataset, mix
from .vasp import VaspDataset, parse_poscar

__all__ = [
    "AutoLoader",
    "Hardware",
    "LoaderConfig",
    "LoaderSet",
    "auto_config",
    "auto_loader",
    "detect_hardware",
    "Structures",
    "CifDataset",
    "Filter",
    "HDF5Dataset",
    "InMemoryDataset",
    "MixedDataset",
    "OnDevice",
    "Source",
    "VaspDataset",
    "available_datasets",
    "dataset_url",
    "load_dataset",
    "mix",
    "parse_cif",
    "parse_poscar",
]
