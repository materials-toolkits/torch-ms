#!/usr/bin/env python
"""Benchmark of the loaders of a filtered and split dataset, made two ways.

* pipeline: a pipeline of torchms, Keep then Split, given to auto_loader with
  the file, Source(file, pipeline). Its selections are kept in a file next to
  the dataset, and read from it after the first time.
* manual: the same Filter applied by hand to batches read from the file, a
  random split by hand, then the parts, dataset.subset(indices), given to
  auto_loader. Nothing is kept: the dataset is read each time.

For each one: the duration of the selection alone, the pipeline or the
filter and the split by hand, and the time to make the train, val and test
loaders with it, each the first time and again. Times are
measured by torch.utils.benchmark: repeated for at least --min-run-time
seconds, the GPU waited for. The report is printed in Markdown, and written to
a file with --output.

    uv run python benchmarks/pipeline.py                     # lematerial, 5.3M
    uv run python benchmarks/pipeline.py --sample 100000
    uv run python benchmarks/pipeline.py mp-20
    uv run python benchmarks/pipeline.py datasets/mp_20/train.hdf5
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils import benchmark

from torchms.data import Filter, HDF5Dataset, LoaderSet, Source, auto_loader
from torchms.data.datasets import resolve_source
from torchms.data.loader import AutoLoader, Keep, Output, Part, Split
from torchms.graph.transforms import AddRadiusGraph

PARTS = ("train", "val", "test")
FRACTIONS = (0.8, 0.1, 0.1)
# structures read at once by the manual filter
READ_BATCH_SIZE = 4096
# atomic numbers of the noble gases, He, Ne, Ar, Kr, Xe and Rn: removed
NOBLE_GASES = (2, 10, 18, 36, 54, 86)

Loaders = list[AutoLoader]


class Benchmark:
    """The two variants on a copy of a file, and the report of their times."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        # a copy, next to which the pipeline writes its selections
        self.directory = tempfile.TemporaryDirectory()  # pylint: disable=R1732
        self.file = Path(self.directory.name) / "data.hdf5"
        # a published dataset is downloaded on the first run
        source = resolve_source(args.source)
        assert isinstance(source, HDF5Dataset)
        if args.sample is None:
            shutil.copy(source.hdf5_file, self.file)
        else:
            self.write_sample(Path(source.hdf5_file), args.sample)

        self.dataset = HDF5Dataset(self.file)
        self.condition = Filter(
            max_atoms=args.max_atoms,
            exclude_elements=NOBLE_GASES,
            max_energy_above_hull=args.max_energy_above_hull,
        )
        self.transform = AddRadiusGraph(args.radius) if args.radius > 0 else None
        self.device = torch.device(
            args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.threads = torch.get_num_threads()

    def write_sample(self, file: Path, size: int) -> None:
        """Random structures of a file, written to the copy."""
        dataset = HDF5Dataset(file)
        indices = np.sort(np.random.default_rng(0).choice(len(dataset), size, False))
        HDF5Dataset.from_structures(
            self.file, (dataset[indices[i : i + 1024]] for i in range(0, size, 1024))
        )

    def sets(self, keys: tuple[str, ...]) -> list[LoaderSet]:
        """The train, val and test sets, of the parts named by keys."""
        batch_size = self.args.batch_size
        train, val, test = keys

        return [
            LoaderSet(
                batch_size, parts=[train], transform=self.transform, shuffle=True
            ),
            LoaderSet(4 * batch_size, parts=[val], transform=self.transform),
            LoaderSet(4 * batch_size, parts=[test], transform=self.transform),
        ]

    def pipeline(self) -> Keep:
        """The pipeline of torchms: the condition, then the random split."""
        parts = (Part(Output(part), share) for part, share in zip(PARTS, FRACTIONS))
        split = Split(*parts, seed=0)

        return Keep(split, self.condition)

    def pipeline_parts(self) -> list[torch.Tensor]:
        """Indices of the train, val and test parts, selected by the pipeline."""
        selections = self.pipeline().select(self.file)

        return [selections[part] for part in PARTS]

    def pipeline_loaders(self) -> Loaders:
        """The loaders of the parts selected by the pipeline."""
        return auto_loader(
            Source(self.file, self.pipeline(), name="data"),
            self.sets(tuple(f"data/{part}" for part in PARTS)),
            device=self.device,
            probe=self.args.probe,
        )

    def manual_parts(self) -> list[torch.Tensor]:
        """Indices of the train, val and test parts, filtered and split by hand."""
        masks = []
        for start in range(0, len(self.dataset), READ_BATCH_SIZE):
            structures = self.dataset[start : start + READ_BATCH_SIZE]
            masks.append(self.condition(structures.to(self.device)).cpu())
        kept = torch.cat(masks).nonzero().squeeze(1)

        generator = torch.Generator().manual_seed(0)
        order = kept[torch.randperm(len(kept), generator=generator)]
        ends = [round(sum(FRACTIONS[: i + 1]) * len(kept)) for i in range(2)]

        return [part.sort().values for part in order.tensor_split(ends)]

    def manual_loaders(self) -> Loaders:
        """The loaders of parts filtered and split by hand."""
        return auto_loader(
            [
                Source(self.dataset.subset(indices), name=part)
                for part, indices in zip(PARTS, self.manual_parts())
            ],
            self.sets(PARTS),
            device=self.device,
            probe=self.args.probe,
        )

    def forget_selections(self) -> None:
        """Remove the file of the selections of the pipeline."""
        for file in self.file.parent.glob(f"{self.file.stem}.selections.*.json"):
            file.unlink()

    def seconds(self, function: Callable[[], object]) -> float:
        """Median duration of a call, measured by torch.utils.benchmark."""
        timer = benchmark.Timer(
            stmt="function()", globals={"function": function}, num_threads=self.threads
        )

        return timer.blocked_autorange(min_run_time=self.args.min_run_time).median

    def first_and_again(self, function: Callable[[], object]) -> list[str]:
        """Seconds of a call without the selections of the pipeline, then with."""

        def first_time() -> object:
            self.forget_selections()
            return function()

        first = self.seconds(first_time)
        function()  # the selections, kept for the next calls

        return [f"{first:.3f}", f"{self.seconds(function):.3f}"]

    def measure(
        self,
        name: str,
        select: Callable[[], list[torch.Tensor]],
        make: Callable[[], Loaders],
    ) -> list[object]:
        """The row of a variant: the sizes of its parts and its times."""
        sizes = " / ".join(f"{len(part):,}" for part in select())

        return [name, sizes, *self.first_and_again(select), *self.first_and_again(make)]

    def check(self) -> str:
        """Whether both variants keep the same structures."""
        pipeline = torch.cat(self.pipeline_parts()).sort().values
        manual = torch.cat(self.manual_parts()).sort().values

        if torch.equal(pipeline, manual):
            return f"Both variants keep the same {len(pipeline):,} structures."
        return (
            f"**The variants keep different structures**: {len(pipeline):,} and "
            f"{len(manual):,}."
        )

    def setting(self) -> str:
        """The section on the data and the machine."""
        gpu = "none"
        if self.device.type == "cuda":
            gpu = torch.cuda.get_device_name(self.device)
        num_atoms = self.dataset.dataset("num_atoms")[:]
        sample = " drawn at random" if self.args.sample is not None else ""
        transform = "none"
        if self.transform is not None:
            transform = f"`AddRadiusGraph({self.args.radius:g})`"

        return "\n".join(
            [
                "## Setting",
                "",
                f"- dataset: `{self.args.source}`, {len(self.dataset):,} structures"
                f"{sample}, {num_atoms.mean():.1f} atoms per structure on average",
                f"- kept: at most {self.args.max_atoms} atoms, without noble gas, "
                f"at most {self.args.max_energy_above_hull:g} eV/atom above the "
                "hull",
                f"- split {' / '.join(f'{f:g}' for f in FRACTIONS)}",
                f"- batches of {self.args.batch_size} for train, "
                f"{4 * self.args.batch_size} for val and test, transform {transform}",
                f"- device: {self.device}, GPU: {gpu}, CPU: {os.cpu_count()} threads",
                f"- torch {torch.__version__}, Python {platform.python_version()}",
                "- times: median of runs over at least "
                f"{self.args.min_run_time:g} s (`torch.utils.benchmark`)",
            ]
        )

    def run(self) -> str:
        """Measure both variants, and give the report."""
        rows = []
        variants = (
            ("pipeline", self.pipeline_parts, self.pipeline_loaders),
            ("manual", self.manual_parts, self.manual_loaders),
        )
        for name, select, make in variants:
            print(f"measuring: {name} ...", flush=True)
            rows.append(self.measure(name, select, make))

        header = [
            "variant",
            "train / val / test",
            "selection, first time (s)",
            "selection, again (s)",
            "loaders, first time (s)",
            "loaders, again (s)",
        ]
        table = [
            "| " + " | ".join(header) + " |",
            "|---|" + "---:|" * (len(header) - 1),
        ]
        table += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]

        sections = [
            "# Loaders of a filtered dataset: pipeline or by hand",
            self.setting(),
            "## Times",
            "The selection is the pipeline, `pipeline.select(file)`, or the "
            "filter and the split by hand; the loaders are made by "
            "`auto_loader` with it, the selection included. The pipeline reads "
            "its selections from their file after the first time; the manual "
            "filter reads the dataset each time. Both split at "
            "random, each its own way: the parts have the same sizes, not the "
            "same structures.",
            "\n".join(table),
            self.check(),
        ]

        return "\n\n".join(sections) + "\n"


def parse_args() -> argparse.Namespace:
    """The arguments of the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "source",
        nargs="?",
        default="lematerial",
        help="name of a published dataset, or path of an HDF5 file (lematerial)",
    )
    parser.add_argument("--output", type=Path, help="Markdown file of the report")
    parser.add_argument(
        "--sample",
        type=int,
        help="measure on this number of structures drawn at random",
    )
    parser.add_argument(
        "--max-atoms", type=int, default=16, help="structures kept: at most this size"
    )
    parser.add_argument(
        "--max-energy-above-hull",
        type=float,
        default=0.1,
        help="structures kept: at most this energy above the hull, in eV/atom",
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="structures per batch of train"
    )
    parser.add_argument(
        "--radius", type=float, default=5.0, help="cutoff of the graphs, 0 for none"
    )
    parser.add_argument("--device", help="device of the batches, the GPU by default")
    parser.add_argument(
        "--probe",
        action="store_true",
        help="let auto_loader measure the size of its large batches",
    )
    parser.add_argument(
        "--min-run-time", type=float, default=1.0, help="seconds per measure, at least"
    )

    return parser.parse_args()


def main() -> None:
    """Run the benchmark, print the report and write it."""
    args = parse_args()
    report = Benchmark(args).run()

    print()
    print(report)
    if args.output is not None:
        args.output.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
