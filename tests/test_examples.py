"""The examples run as they are."""

import dataclasses
import runpy
import sys
from pathlib import Path

import torch

from torchms.data import HDF5Dataset, Structures

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_from_file(monkeypatch, capsys):
    """The loaders of example structures, from train.yaml."""
    script = EXAMPLES / "pipeline" / "from_file.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--device", "cpu", "--epochs", "1"])

    runpy.run_path(str(script), run_name="__main__")

    out = capsys.readouterr().out
    # 300 structures, 80 % in train and 10 % in val
    assert "train: 240 structures, 2 batches" in out
    assert "val: 30 structures, 1 batches" in out
    assert "epoch 0:" in out


def test_mixed_sets(monkeypatch, capsys, tmp_path):
    """Two files of example structures in place of lematerial and mp-20."""
    examples = Structures.collate(
        [Structures.diamond(), Structures.zincblende(), Structures.water()] * 100
    )
    n_struct = len(examples.num_atoms)

    # every structure stable; the waters, 3 atoms, are the small ones, the
    # cells of diamond and zincblende, 8 atoms, the large ones
    lematerial = tmp_path / "lematerial.hdf5"
    HDF5Dataset.from_structures(
        lematerial,
        dataclasses.replace(examples, energy_above_hull=torch.zeros(n_struct)),
    )
    # a third of the structures in each part
    mp20 = tmp_path / "mp-20.hdf5"
    split = torch.arange(n_struct, dtype=torch.float32) % 3
    HDF5Dataset.from_structures(
        mp20, dataclasses.replace(examples, properties={"split": split})
    )

    script = EXAMPLES / "pipeline" / "mixed_sets.py"
    arguments = ["--lematerial", str(lematerial), "--mp-20", str(mp20)]
    arguments += ["--max-atoms", "3", "--batch-size", "8", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", [str(script), *arguments])

    runpy.run_path(str(script), run_name="__main__")

    out = capsys.readouterr().out
    # 80 small structures in train, 4 per batch: the shortest part
    assert "train: 20 batches per epoch" in out
    # 10 small structures of lematerial and 100 of mp-20, 32 per batch
    assert "val: 110 structures, 4 batches" in out
    assert "first batch: 4 / 2 / 2" in out


def test_joined(monkeypatch, capsys, tmp_path):
    """Two files of example structures together half of every batch."""
    script = EXAMPLES / "pipeline" / "joined.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--device", "cpu"])
    monkeypatch.setenv("TORCHMS_CACHE", str(tmp_path / "cache"))

    runpy.run_path(str(script), run_name="__main__")

    out = capsys.readouterr().out
    assert (
        "datasets of train: ['crystals.hdf5', 'molecules.hdf5', 'others.hdf5']" in out
    )
    # 80 crystals and 50 molecules, 80 others: the others run out first, 8 by batch
    assert "train: 10 batches per epoch" in out
    assert "val: 40 structures, 2 batches" in out
    batch = next(line for line in out.splitlines() if line.startswith("a batch"))
    crystals, molecules, others = (int(n) for n in batch.split(": ")[1].split(" / "))
    assert crystals + molecules == 8 and others == 8
