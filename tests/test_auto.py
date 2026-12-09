"""Loader configured for the hardware at hand."""

import resource
import subprocess
import sys
import textwrap
import types
from dataclasses import dataclass, replace

import pytest
import torch
from helpers.loaders import Loaders

from torchms.data import (
    HDF5Dataset,
    InMemoryDataset,
    LoaderConfig,
    LoaderSet,
    Source,
    Structures,
    auto_loader,
    detect_hardware,
)
from torchms.data.loader import Keep, Output
from torchms.data.loader import config as loader_config
from torchms.data.loader import hardware
from torchms.data.loader.config import auto_config, batch_candidates, probe_batch_size
from torchms.data.loader.hardware import Hardware
from torchms.data.augmentation import LatticeRotation
from torchms.graph.transforms import AddRadiusGraph, AddTriplets

GB = 2**30
MB = 2**20
N = 23


@pytest.fixture
def structures() -> list[Structures]:
    generator = torch.Generator().manual_seed(0)

    return [
        Structures(
            lattice=(4.0 * torch.eye(3) + torch.rand(3, 3, generator=generator))[None],
            x=torch.rand(1 + i % 5, 3, generator=generator),
            z=torch.randint(1, 90, (1 + i % 5,), generator=generator),
            total_energy=[float(i)],
        )
        for i in range(N)
    ]


@pytest.fixture
def hdf5(tmp_path, structures) -> HDF5Dataset:
    hdf5_path = tmp_path / "test.hdf5"
    HDF5Dataset.from_structures(hdf5_path, structures)

    return HDF5Dataset(hdf5_path)


def gpu(total: float, free: float | None = None, ram: float = 64, cpus: int = 32):
    """Made-up machine with a GPU, sizes in GB."""
    free = total if free is None else free

    return Hardware(
        cpus=cpus,
        ram_available=int(ram * GB),
        device=torch.device("cuda"),
        gpu_name="made up",
        gpu_free=int(free * GB),
        gpu_total=int(total * GB),
    )


def no_gpu(ram: float = 16, cpus: int = 8) -> Hardware:
    return Hardware(cpus=cpus, ram_available=int(ram * GB), device=torch.device("cpu"))


def chain():
    add_graph, add_triplets = AddRadiusGraph(3.0, geometry=True), AddTriplets()

    return lambda structures: add_triplets(add_graph(structures))


class TestRules:
    def test_small_dataset_on_a_large_gpu(self):
        config = auto_config(27136, 10 * MB, 128, gpu(80))

        assert config.storage == "gpu"
        assert config.num_workers == 0
        assert config.graphs_on == "device"
        assert config.loader_batch_size == 8192

    def test_small_gpu_builds_on_smaller_batches(self):
        config = auto_config(27136, 10 * MB, 128, gpu(8))

        assert config.storage == "gpu"
        assert config.loader_batch_size == 2048

    def test_dataset_too_large_for_the_gpu_goes_in_ram(self):
        # 4 GB is more than 20 % of the 8 GB of the GPU, less than half the RAM
        config = auto_config(5_000_000, 4 * GB, 128, gpu(8, ram=64))

        assert config.storage == "ram"
        assert config.num_workers == 0
        assert config.graphs_on == "device"

    def test_free_memory_counts_not_the_total(self):
        config = auto_config(271325, 204 * MB, 128, gpu(80, free=0.5))

        assert config.storage == "ram"

    def test_dataset_too_large_for_memory_stays_in_its_file(self):
        config = auto_config(5_000_000, 4 * GB, 128, gpu(8, ram=6, cpus=12))

        assert config.storage == "file"
        assert config.num_workers == 11
        assert config.graphs_on == "device"

    def test_workers_are_capped(self):
        config = auto_config(5_000_000, 4 * GB, 128, gpu(8, ram=6, cpus=64))

        assert config.num_workers == 16

    def test_unknown_ram_stays_in_its_file(self):
        hardware = replace(gpu(8), ram_available=None)

        assert auto_config(5_000_000, 4 * GB, 128, hardware).storage == "file"

    def test_without_gpu(self):
        config = auto_config(27136, 10 * MB, 128, no_gpu(cpus=8))

        assert config.storage == "ram"
        assert config.graphs_on == "workers"
        assert config.num_workers == 7
        assert config.loader_batch_size == 128

    def test_without_gpu_and_one_core(self):
        config = auto_config(27136, 10 * MB, 128, no_gpu(cpus=1))

        assert config.num_workers == 0

    def test_storage_given(self):
        config = auto_config(27136, 10 * MB, 128, gpu(80), storage="file")

        assert config.storage == "file"
        assert config.num_workers == 16

    @pytest.mark.parametrize("batch_size", [1, 32, 100, 128, 300])
    @pytest.mark.parametrize("n_structures", [50, 1000, 27136])
    def test_large_batch_is_a_multiple(self, batch_size, n_structures):
        config = auto_config(n_structures, MB, batch_size, gpu(80))

        assert config.loader_batch_size % batch_size == 0
        assert batch_size <= config.loader_batch_size <= max(8192, batch_size)
        # not more than twice the dataset
        assert config.loader_batch_size < max(2 * n_structures, 2 * batch_size)

    def test_every_choice_has_a_reason(self):
        for hardware in (gpu(80), gpu(8, ram=6), no_gpu()):
            config = auto_config(27136, 10 * MB, 128, hardware)

            assert len(config.reasons) >= 2
            text = str(config)
            assert f"by batches of {config.loader_batch_size}" in text
            assert all(reason in text for reason in config.reasons)

    def test_candidates(self):
        assert batch_candidates(128, 27136) == [128, 256, 512, 1024, 2048, 4096, 8192]
        assert batch_candidates(128, 300) == [128, 256, 512]
        assert batch_candidates(128, 100) == [128]
        assert batch_candidates(10000, 10**6) == [10000]


class TestHardware:
    def test_detected(self):
        hardware = detect_hardware("cpu")

        assert hardware.cpus >= 1
        assert hardware.device == torch.device("cpu")
        assert hardware.gpu_name is None and hardware.gpu_free is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
    def test_gpu_detected(self):
        hardware = detect_hardware()

        assert hardware.device.type == "cuda"
        assert hardware.gpu_name
        assert 0 < hardware.gpu_free <= hardware.gpu_total

    def test_cores_of_the_job(self, monkeypatch):
        monkeypatch.setattr(hardware.os, "sched_getaffinity", lambda pid: {0, 1, 2})

        assert detect_hardware("cpu").cpus == 3

    def files(self, tmp_path, monkeypatch, meminfo=None, limit=None, usage=None):
        """A made-up system: the memory of the machine, and a cgroup two levels deep."""
        path = tmp_path / "meminfo"
        if meminfo is not None:
            path.write_text(f"MemTotal: 99 kB\nMemAvailable:   {meminfo} kB\n")
        monkeypatch.setattr(hardware, "MEMINFO", path)

        root = tmp_path / "cgroup"
        job = root / "slurm" / "job_1"
        job.mkdir(parents=True)
        (tmp_path / "proc").write_text("0::/slurm/job_1\n")
        monkeypatch.setattr(hardware, "PROC_CGROUP", tmp_path / "proc")
        monkeypatch.setattr(hardware, "CGROUP_ROOT", root)
        monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)

        for directory in (root, job.parent, job):
            (directory / "memory.max").write_text("max\n")
            (directory / "memory.current").write_text("5\n")
        if limit is not None:
            (job / "memory.max").write_text(f"{limit}\n")
        if usage is not None:
            (job / "memory.current").write_text(f"{usage}\n")

        return root

    def test_ram_of_the_machine(self, tmp_path, monkeypatch):
        self.files(tmp_path, monkeypatch, meminfo=1000)

        assert hardware.available_ram() == 1000 * 1024

    def test_ram_of_the_job(self, tmp_path, monkeypatch):
        self.files(tmp_path, monkeypatch, meminfo=10**8, limit=64 * GB, usage=4 * GB)

        assert hardware.available_ram() == 60 * GB

    def test_limit_of_a_cgroup_above(self, tmp_path, monkeypatch):
        root = self.files(tmp_path, monkeypatch, meminfo=10**8)
        (root / "slurm" / "memory.max").write_text(f"{8 * GB}\n")
        (root / "slurm" / "memory.current").write_text(f"{GB}\n")

        assert hardware.available_ram() == 7 * GB

    def test_cgroups_of_the_first_version(self, tmp_path, monkeypatch):
        root = self.files(tmp_path, monkeypatch, meminfo=10**8)
        (tmp_path / "proc").write_text("3:cpu,cpuacct:/a\n7:memory:/slurm/job_1\n")
        job = root / "memory" / "slurm" / "job_1"
        job.mkdir(parents=True)
        (job / "memory.limit_in_bytes").write_text(f"{16 * GB}\n")
        (job / "memory.usage_in_bytes").write_text(f"{GB}\n")

        assert hardware.available_ram() == 15 * GB

    def test_memory_asked_to_slurm(self, tmp_path, monkeypatch):
        self.files(tmp_path, monkeypatch, meminfo=10**8)
        monkeypatch.setenv("SLURM_MEM_PER_NODE", "8192")

        assert hardware.available_ram() == 8 * GB

    def test_job_without_limit(self, tmp_path, monkeypatch):
        self.files(tmp_path, monkeypatch, meminfo=1000)

        assert hardware.available_ram() == 1000 * 1024

    def test_unknown_ram(self, tmp_path, monkeypatch):
        self.files(tmp_path, monkeypatch)
        monkeypatch.setattr(hardware, "PROC_CGROUP", tmp_path / "missing")

        assert hardware.available_ram() is None
        assert detect_hardware("cpu").ram_available is None


class FakeLimits:
    """The resource module of a made-up process: its limits of open files."""

    RLIMIT_NOFILE = resource.RLIMIT_NOFILE
    RLIM_INFINITY = resource.RLIM_INFINITY

    def __init__(self, soft: int, hard: int):
        self.limits = (soft, hard)
        self.set = 0

    def getrlimit(self, kind):
        assert kind == self.RLIMIT_NOFILE
        return self.limits

    def setrlimit(self, kind, limits):
        assert kind == self.RLIMIT_NOFILE
        self.limits = limits
        self.set += 1


class TestOpenFiles:
    """Hardware.allow_open_files: enough open files for the workers of a DataLoader.

    Why it exists: a worker of a DataLoader sends each tensor of a batch to the
    training process as a file descriptor, open until the batch is used. A
    batch with its graphs has dozens of tensors, and several batches are on
    their way: under the soft limit of open files of a shell, often 1024 and
    lower, the loader fails with "RuntimeError: received 0 items of ancdata".
    auto_loader and Node.select raise the soft limit before they start
    workers; the limit is raised, never lowered, and never above the hard one.
    """

    def limits(self, monkeypatch, soft: int, hard: int) -> FakeLimits:
        fake = FakeLimits(soft, hard)
        monkeypatch.setattr(hardware, "resource", fake)

        return fake

    def test_a_low_limit_is_raised(self, monkeypatch):
        fake = self.limits(monkeypatch, 1024, 2**19)

        assert Hardware.allow_open_files() == hardware.OPEN_FILES
        assert fake.limits == (hardware.OPEN_FILES, 2**19)

    def test_up_to_the_hard_limit(self, monkeypatch):
        fake = self.limits(monkeypatch, 256, 4096)

        assert Hardware.allow_open_files() == 4096
        assert fake.limits == (4096, 4096)

    def test_an_unlimited_hard_limit(self, monkeypatch):
        fake = self.limits(monkeypatch, 1024, resource.RLIM_INFINITY)

        assert Hardware.allow_open_files() == hardware.OPEN_FILES
        assert fake.limits == (hardware.OPEN_FILES, resource.RLIM_INFINITY)

    @pytest.mark.parametrize(
        "soft", [hardware.OPEN_FILES, 2**19, resource.RLIM_INFINITY]
    )
    def test_a_higher_limit_is_kept(self, monkeypatch, soft):
        """A process which allows more files keeps its limit: it is never lowered."""
        fake = self.limits(monkeypatch, soft, resource.RLIM_INFINITY)

        assert Hardware.allow_open_files() == soft
        assert fake.limits == (soft, resource.RLIM_INFINITY) and fake.set == 0

    def test_a_hard_limit_already_reached(self, monkeypatch):
        fake = self.limits(monkeypatch, 512, 512)

        assert Hardware.allow_open_files() == 512
        assert fake.set == 0

    def test_without_limits(self, monkeypatch):
        """Windows has no resource module: nothing to raise."""
        monkeypatch.setattr(hardware, "resource", None)

        assert Hardware.allow_open_files() == -1

    def test_raised_before_the_workers_start(self, hdf5, monkeypatch):
        calls = []
        monkeypatch.setattr(Hardware, "allow_open_files", lambda: calls.append(1))

        with_workers = LoaderConfig("file", 4, 1, "device")
        auto_loader(hdf5.hdf5_file, LoaderSet(4, config=with_workers), device="cpu")
        assert len(calls) == 1

        Keep(Output("a"), Every()).select(hdf5, cache=False, config=with_workers)
        assert len(calls) == 2

        # no worker, nothing to raise
        without = LoaderConfig("file", 4, 0, "device")
        auto_loader(hdf5.hdf5_file, LoaderSet(4, config=without), device="cpu")
        Keep(Output("a"), Every()).select(hdf5, cache=False, config=without)
        assert len(calls) == 2

    @pytest.mark.timeout(120)
    def test_workers_under_a_low_limit(self, hdf5):
        """The failure it prevents: workers building graphs, 64 open files allowed."""
        script = textwrap.dedent(f"""
            import resource
            from torchms.data import LoaderConfig, LoaderSet, auto_loader
            from torchms.graph.transforms import AddRadiusGraph, AddTriplets

            resource.setrlimit(
                resource.RLIMIT_NOFILE,
                (64, resource.getrlimit(resource.RLIMIT_NOFILE)[1]),
            )
            graphs = AddRadiusGraph(3.0, geometry=True)
            loader = auto_loader(
                {str(hdf5.hdf5_file)!r},
                LoaderSet(
                    1,
                    transform=lambda s: AddTriplets()(graphs(s)),
                    config=LoaderConfig("file", 1, 4, "workers"),
                ),
                device="cpu",
            )
            for epoch in range(3):
                for structures in loader:
                    pass
            print("ok")
            """)
        run = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )

        assert run.returncode == 0, run.stderr[-2000:]
        assert run.stdout.strip() == "ok"


@dataclass(frozen=True)
class Every:
    """A condition which keeps every structure."""

    def __call__(self, structures: Structures) -> torch.Tensor:
        return torch.ones(len(structures.num_atoms), dtype=torch.bool)


class TestSource:
    def test_path(self, hdf5):
        loader = Loaders.one(hdf5.hdf5_file, batch_size=4, device="cpu")

        assert len(loader.dataset) == N

    def test_datasets(self, hdf5):
        for source in (hdf5, InMemoryDataset.from_hdf5(hdf5)):
            loader = Loaders.one(source, batch_size=4, device="cpu")
            assert sum(len(batch.num_atoms) for batch in loader) == N

    def test_dataset_in_memory_stays_where_it_is(self, hdf5):
        loader = Loaders.one(
            InMemoryDataset.from_hdf5(hdf5), batch_size=4, device="cpu"
        )

        assert loader.config.storage == "ram"
        assert "given" in loader.config.reasons[0]

    def test_published_dataset(self, hdf5, monkeypatch):
        calls = []

        def download(repo_id, filename, repo_type=None, **kwargs):
            calls.append((repo_id, filename, repo_type, kwargs))
            return hdf5.hdf5_file

        hub = types.ModuleType("huggingface_hub")
        setattr(hub, "hf_hub_download", download)
        monkeypatch.setitem(sys.modules, "huggingface_hub", hub)

        loader = Loaders.one(Source("mp-20", revision="v1"), batch_size=4, device="cpu")
        again = Loaders.one("MP_20", batch_size=4, device="cpu")

        assert len(loader.dataset) == len(again.dataset) == N
        assert calls[0] == (
            "materials-toolkits/mp-20",
            "all.hdf5",
            "dataset",
            {"revision": "v1"},
        )
        assert calls[1][:2] == ("materials-toolkits/mp-20", "all.hdf5")

    def test_unknown_name(self):
        with pytest.raises(KeyError, match="unknown dataset"):
            Loaders.one("not-a-dataset", batch_size=4, device="cpu")

    def test_dataset_with_a_transform(self, hdf5):
        hdf5.transform = LatticeRotation()

        with pytest.raises(ValueError, match="augment"):
            Loaders.one(hdf5, batch_size=4, device="cpu")

    def test_batch_size(self, hdf5):
        with pytest.raises(ValueError, match="positive"):
            Loaders.one(hdf5, batch_size=0, device="cpu")


def configs(device: str) -> list[LoaderConfig]:
    """One configuration per way of loading, for batches of 4 on a device."""
    made = [
        LoaderConfig("ram", 4, 0, "workers"),
        LoaderConfig("file", 4, 0, "workers"),
        LoaderConfig("file", 4, 2, "workers"),
        LoaderConfig("ram", 8, 0, "device"),
        LoaderConfig("file", 8, 0, "device"),
        LoaderConfig("file", 8, 2, "device"),
        LoaderConfig("ram", 4, 0, "device"),
    ]
    if device == "cuda":
        made.append(LoaderConfig("gpu", 8, 0, "device"))

    return made


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
WAYS = [(device, i) for device in DEVICES for i in range(len(configs(device)))]


@pytest.fixture(params=WAYS, ids=lambda way: f"{way[0]}-{way[1]}")
def way(request) -> tuple[str, int]:
    """A device, and the position of a configuration of configs."""
    return request.param


@pytest.fixture
def device(way) -> torch.device:
    return torch.device(way[0])


@pytest.fixture
def config(way) -> LoaderConfig:
    device, i = way

    return configs(device)[i]


@pytest.mark.timeout(120)
class TestLoader:
    def test_every_structure_once_with_its_graph(
        self, hdf5, structures, config, device
    ):
        loader = Loaders.one(
            hdf5, batch_size=4, transform=chain(), config=config, device=device
        )
        batches = list(loader)

        assert len(batches) == len(loader) == 6
        assert [len(batch.num_atoms) for batch in batches] == [4, 4, 4, 4, 4, 3]
        assert loader.config is config

        for k, batch in enumerate(batches):
            expected = chain()(Structures.collate(structures[4 * k : 4 * k + 4]))

            assert batch.device().type == device.type
            assert batch.graph.device().type == device.type
            assert torch.equal(batch.x.cpu(), expected.x)
            assert torch.equal(batch.graph.edge_index.cpu(), expected.graph.edge_index)
            assert torch.equal(batch.graph.edge_ptr.cpu(), expected.graph.edge_ptr)
            assert torch.equal(batch.triplets.index.cpu(), expected.triplets.index)
            assert torch.allclose(
                batch.graph.edge_distance.cpu(),
                expected.graph.edge_distance,
                atol=1e-5,
            )

    def test_without_transform(self, hdf5, config, device):
        loader = Loaders.one(hdf5, batch_size=4, config=config, device=device)

        energy = torch.cat([batch.total_energy for batch in loader])
        assert energy.tolist() == list(range(N))
        assert all(batch.graph is None for batch in loader)

    def test_drop_last(self, hdf5, config, device):
        loader = Loaders.one(
            hdf5, batch_size=4, config=config, device=device, drop_last=True
        )

        assert len(loader) == 5
        assert [len(batch.num_atoms) for batch in loader] == [4] * 5

    def test_shuffle(self, hdf5, config, device):
        generator = torch.Generator().manual_seed(0)
        loader = Loaders.one(
            hdf5,
            batch_size=4,
            config=config,
            device=device,
            shuffle=True,
            generator=generator,
        )

        first = torch.cat([batch.total_energy for batch in loader]).tolist()
        second = torch.cat([batch.total_energy for batch in loader]).tolist()

        assert sorted(first) == sorted(second) == list(range(N))
        assert first != list(range(N))
        assert first != second

    def test_same_seed_same_order(self, hdf5, config, device):
        orders = []
        for _ in range(2):
            loader = Loaders.one(
                hdf5,
                batch_size=4,
                config=config,
                device=device,
                shuffle=True,
                generator=torch.Generator().manual_seed(1),
            )
            orders.append(torch.cat([batch.total_energy for batch in loader]).tolist())

        assert orders[0] == orders[1]

    def test_augmentations_before_the_graphs(self, hdf5, structures, config, device):
        loader = Loaders.one(
            hdf5,
            batch_size=4,
            config=config,
            device=device,
            transform=AddRadiusGraph(3.0, geometry=True),
            augment=LatticeRotation(),
        )
        batches = list(loader)

        original = Structures.collate(structures[:4])
        first = batches[0]
        # rotated cells, whose graph is the one of the rotated cells
        assert not torch.allclose(first.lattice.cpu(), original.lattice, atol=1e-3)
        assert torch.allclose(
            first.lattice.norm(dim=-1).cpu(), original.lattice.norm(dim=-1), atol=1e-4
        )
        assert first.graph is not None
        assert torch.allclose(
            first.graph.edge_distance, first.graph.edges_distances(), atol=1e-5
        )

    def test_where_the_dataset_is(self, hdf5, config, device):
        loader = Loaders.one(hdf5, batch_size=4, config=config, device=device)

        if config.storage == "file":
            assert isinstance(loader.dataset, HDF5Dataset)
        else:
            assert isinstance(loader.dataset, InMemoryDataset)
            expected = "cuda" if config.storage == "gpu" else "cpu"
            assert loader.dataset.device().type == expected


class TestConfig:
    def test_detected_without_gpu(self, hdf5):
        loader = Loaders.one(hdf5, batch_size=4, transform=chain(), device="cpu")

        assert loader.hardware.device == torch.device("cpu")
        assert loader.config.graphs_on == "workers"
        assert loader.config.loader_batch_size == 4
        assert loader.hardware.gpu_name is None
        assert sum(len(batch.num_atoms) for batch in loader) == N

    def test_config_of_another_loader(self, hdf5):
        loader = Loaders.one(hdf5, batch_size=4, transform=chain(), device="cpu")
        config = replace(loader.config, storage="file", num_workers=0)

        again = Loaders.one(hdf5, batch_size=4, transform=chain(), config=config)

        assert again.config.storage == "file"
        assert isinstance(again.dataset, HDF5Dataset)
        assert sum(len(batch.num_atoms) for batch in again) == N

    def test_large_batch_must_be_a_multiple(self, hdf5):
        config = LoaderConfig("ram", 6, 0, "device")

        with pytest.raises(ValueError, match="multiple of the batch size, 4"):
            Loaders.one(hdf5, batch_size=4, config=config, device="cpu")

    def test_dataset_in_memory_has_no_file(self, hdf5):
        config = LoaderConfig("file", 4, 0, "workers")

        with pytest.raises(ValueError, match="no file"):
            Loaders.one(
                InMemoryDataset.from_hdf5(hdf5),
                batch_size=4,
                config=config,
                device="cpu",
            )

    def test_gpu_storage_needs_a_gpu(self, hdf5):
        config = LoaderConfig("gpu", 4, 0, "device")

        with pytest.raises(ValueError, match="give auto_loader a GPU"):
            Loaders.one(hdf5, batch_size=4, config=config, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
class TestProbe:
    @staticmethod
    def sample(n: int) -> Structures:
        return Structures.collate([Structures.diamond()] * n).to("cuda")

    def test_chooses_a_candidate(self):
        candidates = [4, 8, 16, 32, 64]
        chosen, lines = probe_batch_size(
            self.sample(64), AddRadiusGraph(3.0), 4, candidates, budget=GB
        )

        assert chosen in candidates
        assert len(lines) == len(candidates)
        assert all("structures/s" in line for line in lines)

    def test_memory_budget(self):
        # the graphs of 64 diamonds take more than 100 kB
        chosen, lines = probe_batch_size(
            self.sample(64), AddRadiusGraph(3.0), 4, [4, 64], budget=100_000
        )

        assert chosen == 4
        assert "over the" in lines[-1]

    def test_sample_smaller_than_the_candidates(self):
        chosen, lines = probe_batch_size(
            self.sample(8), AddRadiusGraph(3.0), 4, [4, 8, 16, 32], budget=GB
        )

        assert chosen in (4, 8)
        assert len(lines) == 2

    def test_detected_with_a_gpu(self, hdf5):
        loader = Loaders.one(hdf5, batch_size=4, transform=chain(), shuffle=True)
        config = loader.config

        assert loader.hardware.device.type == "cuda"
        assert config.storage == "gpu"
        assert config.graphs_on == "device"
        assert config.loader_batch_size % 4 == 0
        assert config.loader_batch_size in batch_candidates(4, N)
        assert any("structures/s" in reason for reason in config.reasons)

        batches = list(loader)
        assert sum(len(batch.num_atoms) for batch in batches) == N
        assert all(batch.graph.device().type == "cuda" for batch in batches)

    def test_without_probe(self, hdf5):
        loader = Loaders.one(hdf5, batch_size=4, transform=chain(), probe=False)

        assert not any("structures/s" in reason for reason in loader.config.reasons)
        assert sum(len(batch.num_atoms) for batch in loader) == N


class TestSeveralSources:
    @pytest.fixture
    def molecules(self, tmp_path) -> HDF5Dataset:
        generator = torch.Generator().manual_seed(1)
        batch = Structures.collate(
            [
                Structures.molecule(
                    6.0 * torch.rand(2 + i, 3, generator=generator) - 3.0,
                    torch.randint(1, 10, (2 + i,), generator=generator),
                )
                for i in range(7)
            ]
        )
        batch = replace(
            batch, properties={"homo": torch.arange(7, dtype=torch.float32)}
        )
        hdf5_path = tmp_path / "molecules.hdf5"
        HDF5Dataset.from_structures(hdf5_path, batch)

        return HDF5Dataset(hdf5_path)

    def test_crystals_and_molecules(self, hdf5, molecules):
        loader = auto_loader(
            [hdf5.hdf5_file, Source(molecules, name="molecules")],
            LoaderSet(
                6,
                transform=AddRadiusGraph(3.0),
                shuffle=True,
                generator=torch.Generator().manual_seed(0),
            ),
            device="cpu",
        )

        assert loader.config.storage == "ram" and len(loader.dataset) == N + 7

        batches = list(loader)
        periodic = torch.cat([batch.pbc.all(dim=1) for batch in batches])
        homo = torch.cat([batch.properties["homo"] for batch in batches])

        assert len(batches) == len(loader) == 5
        assert periodic.sum() == N and (~periodic).sum() == 7
        # molecules have their property, crystals do not
        assert torch.equal(homo.isnan(), periodic)
        assert homo[~periodic].sort().values.tolist() == list(range(7))
        # the first batches hold both
        assert 0 < batches[0].pbc.all(dim=1).sum() < 6

        for batch in batches:
            molecule = ~batch.pbc.all(dim=1)[batch.graph.edge_batch]
            assert (batch.graph.edge_shift[molecule] == 0).all()

    def test_empty_list(self):
        with pytest.raises(ValueError, match="at least one"):
            auto_loader([], LoaderSet(4), device="cpu")

    def test_datasets_too_large_for_memory(self, hdf5, monkeypatch):
        monkeypatch.setattr(loader_config, "RAM_SHARE", 0.0)

        with pytest.raises(ValueError, match="do not fit"):
            auto_loader(
                [Source(hdf5, name="a"), Source(hdf5, name="b")],
                LoaderSet(4),
                device="cpu",
            )
