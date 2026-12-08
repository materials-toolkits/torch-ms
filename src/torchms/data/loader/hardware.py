"""The machine a loader runs on: its CPU cores, its RAM and its GPU.

detect_hardware reads them once; the RAM is the one the job can use, under the
limit of its cgroup (Slurm, a container) when there is one. See
torchms.data.loader.config for what is chosen from them.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import torch

MEMINFO = Path("/proc/meminfo")
# the cgroup of this process, and where the limits of the cgroups are
PROC_CGROUP = Path("/proc/self/cgroup")
CGROUP_ROOT = Path("/sys/fs/cgroup")


@dataclass(frozen=True)
class Hardware:
    """What a loader can use on this machine.

    Attributes:
        cpus: CPU cores this process can use.
        ram_available: Bytes of RAM available, None if unknown.
        device: Device of the batches.
        gpu_name: Name of the GPU, None without GPU.
        gpu_free: Bytes of GPU memory free, None without GPU.
        gpu_total: Bytes of GPU memory, None without GPU.
    """

    cpus: int
    ram_available: int | None
    device: torch.device
    gpu_name: str | None = None
    gpu_free: int | None = None
    gpu_total: int | None = None


def read_bytes(path: Path) -> int | None:
    """Number written in a file of the system, None if it is not a number."""
    try:
        return int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None


def cgroup_memory() -> list[tuple[Path, Path]]:
    """Files of the limit and of the usage of the memory of this process.

    The cgroup of the process and the ones above it, each of which can have a
    limit, for the two versions of cgroups.
    """
    files = []

    try:
        lines = PROC_CGROUP.read_text(encoding="ascii").splitlines()
    except OSError:
        lines = []

    for line in lines:
        _, controllers, path = line.split(":", maxsplit=2)

        if controllers == "":
            root, limit, usage = CGROUP_ROOT, "memory.max", "memory.current"
        elif "memory" in controllers.split(","):
            root = CGROUP_ROOT / "memory"
            limit, usage = "memory.limit_in_bytes", "memory.usage_in_bytes"
        else:
            continue

        directory = root / path.strip("/")
        while True:
            files.append((directory / limit, directory / usage))
            if directory == root or root not in directory.parents:
                break
            directory = directory.parent

    return files


def available_ram() -> int | None:
    """Bytes of RAM this process can still use, None if unknown.

    The memory available on the machine, and no more than what is left of the
    limit of the job: the one of its cgroup, or the memory asked to Slurm.
    """
    available = None

    try:
        for line in MEMINFO.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass

    limits = []
    for limit_file, usage_file in cgroup_memory():
        limit, usage = read_bytes(limit_file), read_bytes(usage_file)
        # a cgroup without limit has "max", or a number larger than any memory
        if limit is not None and usage is not None and limit < 2**60:
            limits.append(max(limit - usage, 0))

    # Slurm does not always put the memory of a job in a cgroup
    slurm = os.environ.get("SLURM_MEM_PER_NODE", "")
    if slurm.isdigit():
        limits.append(int(slurm) * 2**20)

    for left in limits:
        available = left if available is None else min(available, left)

    return available


def detect_hardware(device: torch.device | str | None = None) -> Hardware:
    """Detect the CPU cores, the RAM and the GPU a loader can use.

    Args:
        device: Device of the batches. By default the GPU if there is one.

    Returns:
        The hardware detected. The cores are the ones of the job under Slurm,
        not the ones of the node.

    Examples:
        >>> hardware = detect_hardware("cpu")
        >>> hardware.cpus >= 1, hardware.gpu_name
        (True, None)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    if hasattr(os, "sched_getaffinity"):
        cpus = len(os.sched_getaffinity(0))
    else:
        cpus = os.cpu_count() or 1

    if device.type != "cuda":
        return Hardware(cpus=cpus, ram_available=available_ram(), device=device)

    free, total = torch.cuda.mem_get_info(device)

    return Hardware(
        cpus=cpus,
        ram_available=available_ram(),
        device=device,
        gpu_name=torch.cuda.get_device_name(device),
        gpu_free=free,
        gpu_total=total,
    )
