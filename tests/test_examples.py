"""The examples run as they are."""

import runpy
import sys
from pathlib import Path

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_pipeline_from_file(monkeypatch, capsys):
    """The loaders of example structures, selected by pipeline.yaml."""
    script = EXAMPLES / "pipeline_from_file" / "load.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--device", "cpu", "--epochs", "1"])

    runpy.run_path(str(script), run_name="__main__")

    out = capsys.readouterr().out
    # 300 structures, 80 % in train and 10 % in val
    assert "train: 240 structures, 2 batches" in out
    assert "val: 30 structures, 1 batches" in out
    assert "epoch 0:" in out
