"""The reader of the checkpoints of TensorFlow, on a small one TensorFlow wrote.

tests/references/reference_tensor_bundle.py wrote tests/data/tensor_bundle: the
checkpoint of a module with variables of every type the reader supports, and
their values as TensorFlow reads them.
"""

import numpy as np
import pytest

from helpers.paths import DATA
from torchms.models.estimator.tensor_bundle import (
    InvalidBundle,
    _varint,
    read_bundle,
)

DIRECTORY = DATA / "tensor_bundle"
SUFFIX = "/.ATTRIBUTES/VARIABLE_VALUE"


def bundle() -> tuple[bytes, bytes]:
    return (
        (DIRECTORY / "small.index").read_bytes(),
        (DIRECTORY / "small.data-00000-of-00001").read_bytes(),
    )


def test_read_bundle_gives_the_values_of_tensorflow():
    variables = read_bundle(*bundle())

    with np.load(DIRECTORY / "values.npz") as expected:
        assert set(expected) <= set(variables)
        for name in expected:
            assert variables[name].dtype == expected[name].dtype, name
            assert variables[name].shape == expected[name].shape, name
            assert np.array_equal(variables[name], expected[name]), name

    assert variables["model/count" + SUFFIX].shape == ()
    assert variables["model/empty" + SUFFIX].shape == (0, 2)


def test_read_bundle_gives_strings_as_bytes():
    variables = read_bundle(*bundle())

    symbols = variables["model/symbols" + SUFFIX]
    assert symbols.dtype == object
    assert symbols.tolist() == [b"Ac", b"Ag", b"Al"]

    # the graph of the objects of the checkpoint is a serialized message
    graph = variables["_CHECKPOINTABLE_OBJECT_GRAPH"]
    assert graph.shape == () and isinstance(graph.item(), bytes)


def test_read_bundle_rejects_other_files():
    index, data = bundle()

    with pytest.raises(InvalidBundle, match="too short"):
        read_bundle(index[:20], data)

    with pytest.raises(InvalidBundle, match="not a table"):
        read_bundle(index[:-1] + b"\x00", data)

    with pytest.raises(InvalidBundle, match="outside of the data"):
        read_bundle(index, data[:100])


def test_read_bundle_rejects_compressed_tables():
    index, data = bundle()

    # the byte after the index block of the table gives its compression
    footer = index[-48:]
    _, position = _varint(footer, 0)
    _, position = _varint(footer, position)
    offset, position = _varint(footer, position)
    size, _ = _varint(footer, position)
    compressed = bytearray(index)
    compressed[offset + size] = 1  # snappy

    with pytest.raises(InvalidBundle, match="compressed"):
        read_bundle(bytes(compressed), data)
