"""Data structures for crystal generation."""

from .auto import (
    AutoLoader,
    Hardware,
    LoaderConfig,
    auto_config,
    detect_hardware,
)
from .batching import Structures
from .cif import CifDataset, parse_cif
from .datasets import available_datasets, dataset_url, load_dataset
from .filters import CoreMofVariant, Filter, Unique
from .hdf5 import HDF5Dataset
from .loader import OnDevice
from .memory import InMemoryDataset, MixedDataset, mix
from .sources import LoaderSet, Source, auto_loader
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
    "CoreMofVariant",
    "Filter",
    "HDF5Dataset",
    "InMemoryDataset",
    "MixedDataset",
    "OnDevice",
    "Source",
    "Unique",
    "VaspDataset",
    "available_datasets",
    "dataset_url",
    "load_dataset",
    "mix",
    "parse_cif",
    "parse_poscar",
]
