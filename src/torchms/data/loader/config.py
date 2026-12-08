"""How a dataset is loaded on the hardware at hand: the choices of auto_loader.

The fastest way to give batches of structures with their graphs depends on the
machine. From what torchms.data.loader.hardware detects, the CPU cores, the RAM
and the GPU, it chooses:

* where the dataset lives: in the memory of the GPU, in RAM, or in its file
  read by workers;
* the size of the batches the graphs are built on, larger than the batches of
  the training and split after: a GPU builds the graphs of one large batch
  much faster than the ones of many small batches;
* the number of workers.

The first choices follow rules on what is detected. The size of the large
batches is measured, by building the graphs of a sample at a few sizes.
"""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import torch

from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.loader.hardware import Hardware
from torchms.data.memory import InMemoryDataset

Transform = Callable[[Structures], Structures]
Storage = Literal["gpu", "ram", "file"]

# bytes of a dataset in memory, as Structures, without its named properties
BYTES_PER_STRUCTURE = 71
BYTES_PER_ATOM = 28

# share of the free memory a dataset can take, and the graphs of a large batch
GPU_SHARE = 0.20
RAM_SHARE = 0.50
BATCH_SHARE = 0.25

# more workers do not read faster, larger batches do not build graphs faster
MAX_WORKERS = 16
MAX_BATCH_SIZE = 8192


@dataclass
class LoaderConfig:
    """How a dataset is loaded, see auto_loader.

    The device of the batches is the one of auto_loader, and their size the
    batch size of its set: a configuration says how they are made.

    Attributes:
        storage: Where the dataset lives: "gpu" in the memory of the GPU,
            "ram" in RAM, "file" in its file read by workers.
        loader_batch_size: Number of structures of the batches read and
            transformed, a multiple of the batch size. They are split in
            batches of the batch size.
        num_workers: Number of workers of the DataLoader, 0 for none.
        graphs_on: Where the transform runs: "device" on the device of the
            batches, "workers" in the workers of the DataLoader.
        reasons: Why each choice was made, one line per choice.

    Examples:
        >>> config = LoaderConfig("ram", 32, 4, "workers")
        >>> print(config)
        dataset in RAM, 4 workers
        graphs built by batches of 32 in the workers
    """

    storage: Storage
    loader_batch_size: int
    num_workers: int
    graphs_on: Literal["device", "workers"]
    reasons: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        places = {"gpu": "on the GPU", "ram": "in RAM", "file": "in its file"}
        workers = f"{self.num_workers} worker" + ("s" if self.num_workers != 1 else "")
        where = "on the device" if self.graphs_on == "device" else "in the workers"
        lines = [
            f"dataset {places[self.storage]}, {workers}",
            f"graphs built by batches of {self.loader_batch_size} {where}",
        ]

        return "\n".join(lines + [f"- {reason}" for reason in self.reasons])


def megabytes(size: float) -> str:
    """A size in bytes, written in MB or GB."""
    if size >= 2**30:
        return f"{size / 2**30:.1f} GB"

    return f"{size / 2**20:.0f} MB"


def batch_candidates(
    batch_size: int, n_structures: int, limit: int = MAX_BATCH_SIZE
) -> list[int]:
    """Sizes of large batches to choose from: batch_size times a power of two.

    Args:
        batch_size: Number of structures of the batches given.
        n_structures: Number of structures of the dataset.
        limit: Largest size.

    Returns:
        Sizes in ascending order, the first one being batch_size. A size is not
        larger than the limit, nor than twice the dataset.

    Examples:
        >>> batch_candidates(128, 27136)
        [128, 256, 512, 1024, 2048, 4096, 8192]
        >>> batch_candidates(100, 1000, limit=500)
        [100, 200, 400]
    """
    sizes = [batch_size]
    while 2 * sizes[-1] <= limit and sizes[-1] < n_structures:
        sizes.append(2 * sizes[-1])

    return sizes


def auto_config(
    n_structures: int,
    dataset_bytes: int,
    batch_size: int,
    hardware: Hardware,
    storage: Storage | None = None,
) -> LoaderConfig:
    """Choose how to load a dataset from its size and from the hardware.

    Rules from measures on a desktop with a small GPU and on a node with an
    H100. The size of the large batches can then be measured, see
    probe_batch_size.

    Args:
        n_structures: Number of structures of the dataset.
        dataset_bytes: Bytes of the dataset in memory.
        batch_size: Number of structures of the batches given.
        hardware: What the loader can use, see detect_hardware.
        storage: Where the dataset lives, if it is already decided.

    Returns:
        The configuration, with the reason of each choice.

    Examples:
        A dataset of 10 MB on a GPU of 80 GB: in the memory of the GPU.

        >>> hardware = Hardware(
        ...     cpus=32, ram_available=64 * 2**30, device=torch.device("cuda"),
        ...     gpu_name="H100", gpu_free=80 * 2**30, gpu_total=80 * 2**30,
        ... )
        >>> config = auto_config(27136, 10 * 2**20, 128, hardware)
        >>> config.storage, config.loader_batch_size, config.num_workers
        ('gpu', 8192, 0)

        Without GPU, the graphs are built in the workers, by small batches.

        >>> hardware = Hardware(8, 16 * 2**30, torch.device("cpu"))
        >>> config = auto_config(27136, 10 * 2**20, 128, hardware)
        >>> config.storage, config.loader_batch_size, config.num_workers
        ('ram', 128, 7)
    """
    reasons = []
    gpu = hardware.device.type == "cuda"
    size = megabytes(dataset_bytes)

    if storage is not None:
        reasons.append(f"dataset {storage}: given")
    elif (
        gpu
        and hardware.gpu_free is not None
        and dataset_bytes <= GPU_SHARE * hardware.gpu_free
    ):
        storage = "gpu"
        reasons.append(
            f"dataset on the GPU: {size} is at most {GPU_SHARE:.0%} of the "
            f"{megabytes(hardware.gpu_free)} free on it"
        )
    elif (
        hardware.ram_available is not None
        and dataset_bytes <= RAM_SHARE * hardware.ram_available
    ):
        storage = "ram"
        reasons.append(
            f"dataset in RAM: {size} is at most {RAM_SHARE:.0%} of the "
            f"{megabytes(hardware.ram_available)} available"
            + (", and too large for the GPU" if gpu else "")
        )
    else:
        storage = "file"
        reasons.append(f"dataset in its file: {size} does not fit in memory")

    workers = max(min(hardware.cpus - 1, MAX_WORKERS), 0)

    if not gpu:
        reasons.append(
            f"no GPU: graphs built in {workers} workers ({hardware.cpus} cores), "
            "by batches of the size given"
        )
        return LoaderConfig(storage, batch_size, workers, "workers", reasons)

    if storage == "file":
        reasons.append(f"{workers} workers read the file ({hardware.cpus} cores)")
    else:
        workers = 0
        reasons.append("no worker: the batches are taken from memory")

    # a small GPU is busy before the largest batches
    limit = MAX_BATCH_SIZE
    if hardware.gpu_total is not None and hardware.gpu_total < 16 * 2**30:
        limit = MAX_BATCH_SIZE // 4
    large = batch_candidates(batch_size, n_structures, limit)[-1]
    reasons.append(
        f"graphs built on the GPU by batches of {large}, split in batches of "
        f"{batch_size}: default for a GPU of "
        f"{megabytes(hardware.gpu_total or 0)}"
    )

    return LoaderConfig(storage, large, workers, "device", reasons)


def probe_batch_size(
    sample: Structures,
    transform: Transform,
    batch_size: int,
    candidates: list[int],
    budget: float,
) -> tuple[int, list[str]]:
    """Measure the best size of the large batches for a transform on a GPU.

    The transform is run on batches of each size then split in batches of
    batch_size, as the loader does. The smallest size within 10 % of the best
    time per structure is kept, among the ones whose memory fits the budget:
    less memory and less delay for the same rate.

    Args:
        sample: Structures of the dataset on the GPU, at least as many as the
            largest candidate to measure.
        transform: Transform building the graphs.
        batch_size: Number of structures of the batches given.
        candidates: Sizes to measure, in ascending order.
        budget: Bytes of GPU memory the graphs of a large batch can take.

    Returns:
        The size chosen, and what was measured, one line per size.
    """
    device = sample.device()
    measured: list[tuple[int, float]] = []
    lines = []

    for size in candidates:
        if size > len(sample.num_atoms):
            break

        part = sample.split(size)[0]
        try:
            transform(part).split(batch_size)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)

            times = []
            for _ in range(3):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                transform(part).split(batch_size)
                torch.cuda.synchronize(device)
                times.append(time.perf_counter() - start)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            lines.append(f"batches of {size}: out of memory")
            break

        memory = torch.cuda.max_memory_allocated(device) - before
        per_structure = statistics.median(times) / size
        line = (
            f"batches of {size}: {1 / per_structure:,.0f} structures/s, "
            f"{megabytes(memory)}"
        )

        if memory > budget:
            lines.append(line + f", over the {megabytes(budget)} allowed")
            break

        lines.append(line)
        measured.append((size, per_structure))

    if not measured:
        return batch_size, lines

    best = min(per_structure for _, per_structure in measured)
    chosen = next(size for size, value in measured if value <= 1.1 * best)

    return chosen, lines


def dataset_size(dataset: HDF5Dataset | InMemoryDataset) -> int:
    """Bytes of a dataset in memory, without reading it."""
    if isinstance(dataset, HDF5Dataset):
        if dataset.indices is None:
            n_atoms = dataset.dataset("x").shape[0]
        else:
            n_atoms = int(dataset.dataset("num_atoms")[...][dataset.indices].sum())
        n_properties = len(dataset.property_names())
    else:
        n_atoms = len(dataset.structures.z)
        n_properties = len(dataset.structures.properties)

    per_structure = BYTES_PER_STRUCTURE + 4 * n_properties

    return per_structure * len(dataset) + BYTES_PER_ATOM * n_atoms


def place(
    source: HDF5Dataset | InMemoryDataset,
    config: LoaderConfig,
    device: torch.device,
) -> HDF5Dataset | InMemoryDataset:
    """The dataset where a configuration says it lives.

    Args:
        source: The dataset, read from its file or in memory.
        config: Its configuration, see detect_config.
        device: The device of the batches: the GPU of a dataset on the GPU.

    Returns:
        The dataset read from its file, or in memory on the GPU or the CPU: a
        dataset read from its file is then read once, a dataset in memory on
        another device is moved. The transform is kept.

    Raises:
        ValueError: If the dataset is in memory and the configuration reads
            it from its file, or if it puts the dataset on the GPU and the
            device is not one.
    """
    if config.storage == "gpu" and device.type != "cuda":
        raise ValueError(
            f"the configuration puts the dataset on the GPU, and the device is "
            f"{device}: give auto_loader a GPU, or another storage"
        )

    if config.storage == "file":
        if not isinstance(source, HDF5Dataset):
            raise ValueError("a dataset in memory has no file to read")
        return source

    where = device if config.storage == "gpu" else torch.device("cpu")
    if isinstance(source, HDF5Dataset):
        return InMemoryDataset.from_hdf5(source, where).with_transform(source.transform)
    if source.device() != where:
        return source.to(where)

    return source


def detect_config(
    dataset: HDF5Dataset | InMemoryDataset,
    batch_size: int,
    hardware: Hardware,
    transform: Transform | None = None,
) -> LoaderConfig:
    """Configuration of a dataset on some hardware, see auto_loader.

    Args:
        dataset: The dataset to load. One in memory stays where it is.
        batch_size: Number of structures of the batches given.
        hardware: What the loader can use.
        transform: Transform building the graphs. With a GPU, the size of the
            large batches is measured with it; without transform it comes
            from the size of the memory of the GPU.
    """
    given: Storage | None = None
    if isinstance(dataset, InMemoryDataset):
        given = "gpu" if dataset.device().type == "cuda" else "ram"

    size = dataset_size(dataset)
    config = auto_config(len(dataset), size, batch_size, hardware, given)

    if transform is None or config.graphs_on != "device":
        return config

    candidates = batch_candidates(batch_size, len(dataset))
    count = min(candidates[-1], len(dataset))
    index = np.sort(np.random.default_rng(0).choice(len(dataset), count, False))

    free = hardware.gpu_free or 0
    if config.storage == "gpu":
        free -= size
    chosen, lines = probe_batch_size(
        dataset[index].to(hardware.device),
        transform,
        batch_size,
        candidates,
        BATCH_SHARE * free,
    )

    reasons = config.reasons[:-1] + [
        f"graphs built on the GPU by batches of {chosen}, split in batches "
        f"of {batch_size}: the smallest within 10 % of the fastest measured"
    ]

    return replace(config, loader_batch_size=chosen, reasons=reasons + lines)
