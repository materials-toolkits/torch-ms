"""Reading of the checkpoints of TensorFlow without TensorFlow.

`tf.train.Checkpoint` writes a "tensor bundle": a file `<prefix>.index`, a
table of the variables, and files `<prefix>.data-<shard>-of-<shards>`, their
values one after the other. The index is a sorted table of LevelDB, whose
values are protocol buffers giving the type, the shape and the place of each
variable in the data. Both formats are simple and stable: they are read here
with the standard library and numpy, so that a model trained with TensorFlow
can load its weights without it.

Only what checkpoints of models use is read: uncompressed tables, numbers and
strings, one shard. Anything else is refused with InvalidBundle.

The formats are the ones of tensorflow/core/util/tensor_bundle and of
tensorflow/core/lib/io/table (from LevelDB), Apache License 2.0.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

# last 8 bytes of a table of LevelDB, little endian
TABLE_MAGIC = 0xDB4775248B80FB57
FOOTER_SIZE = 48
# a block is followed by its type of compression (1 byte) and a CRC (4 bytes)
BLOCK_TRAILER_SIZE = 5
NO_COMPRESSION = 0

# types of tensorflow/core/framework/types.proto which are read
DT_STRING = 7
DTYPES = {
    1: np.dtype("<f4"),  # DT_FLOAT
    2: np.dtype("<f8"),  # DT_DOUBLE
    3: np.dtype("<i4"),  # DT_INT32
    4: np.dtype("<u1"),  # DT_UINT8
    5: np.dtype("<i2"),  # DT_INT16
    6: np.dtype("<i1"),  # DT_INT8
    9: np.dtype("<i8"),  # DT_INT64
    10: np.dtype("bool"),  # DT_BOOL
    19: np.dtype("<f2"),  # DT_HALF
}


class InvalidBundle(Exception):
    """Raised when a file is not a tensor bundle this reader can read."""


def _varint(buffer: bytes, position: int) -> tuple[int, int]:
    """Varint of protocol buffers at a position, and the position after it."""
    value, shift = 0, 0
    while True:
        if position >= len(buffer):
            raise InvalidBundle("truncated varint")
        byte = buffer[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, position
        shift += 7


def _fields(message: bytes) -> list[tuple[int, int | bytes]]:
    """Fields of a protocol buffer: number and value, varint or bytes, in order.

    Examples:
        >>> _fields(bytes([0x08, 0x96, 0x01, 0x12, 0x02, 0x61, 0x62]))
        [(1, 150), (2, b'ab')]
    """
    fields: list[tuple[int, int | bytes]] = []
    position = 0
    while position < len(message):
        key, position = _varint(message, position)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, position = _varint(message, position)
            fields.append((number, value))
        elif wire == 2:
            size, position = _varint(message, position)
            fields.append((number, message[position : position + size]))
            position += size
        elif wire == 5:
            fields.append((number, message[position : position + 4]))
            position += 4
        elif wire == 1:
            fields.append((number, message[position : position + 8]))
            position += 8
        else:
            raise InvalidBundle(f"unknown wire type {wire}")
    return fields


def _block(index: bytes, handle: bytes) -> bytes:
    """Content of the block of a table a handle points to."""
    offset, position = _varint(handle, 0)
    size, _ = _varint(handle, position)
    if offset + size + BLOCK_TRAILER_SIZE > len(index):
        raise InvalidBundle("block outside of the index")
    if index[offset + size] != NO_COMPRESSION:
        raise InvalidBundle("compressed blocks are not supported")
    return index[offset : offset + size]


def _block_entries(block: bytes) -> list[tuple[bytes, bytes]]:
    """Keys and values of a block of a table, keys sharing prefixes expanded."""
    if len(block) < 4:
        raise InvalidBundle("truncated block")
    (num_restarts,) = struct.unpack_from("<I", block, len(block) - 4)
    end = len(block) - 4 * (num_restarts + 1)

    entries, key, position = [], b"", 0
    while position < end:
        shared, position = _varint(block, position)
        unshared, position = _varint(block, position)
        size, position = _varint(block, position)
        key = key[:shared] + block[position : position + unshared]
        position += unshared
        entries.append((key, block[position : position + size]))
        position += size
    return entries


def _table(index: bytes) -> dict[str, bytes]:
    """Keys and values of a table of LevelDB without compression."""
    if len(index) < FOOTER_SIZE:
        raise InvalidBundle("file too short for an index")
    (magic,) = struct.unpack_from("<Q", index, len(index) - 8)
    if magic != TABLE_MAGIC:
        raise InvalidBundle("not a table of LevelDB")

    footer = index[len(index) - FOOTER_SIZE :]
    _, position = _varint(footer, 0)  # handle of the metaindex, not used
    _, position = _varint(footer, position)

    table = {}
    for _, handle in _block_entries(_block(index, footer[position:])):
        for key, value in _block_entries(_block(index, handle)):
            table[key.decode()] = value
    return table


@dataclass(frozen=True)
class _Entry:
    """Place of a variable in the data, from a BundleEntryProto."""

    dtype: int
    shape: tuple[int, ...]
    shard: int
    offset: int
    size: int

    @classmethod
    def parse(cls, message: bytes) -> _Entry:
        """Place of a variable from the bytes of its BundleEntryProto."""
        values: dict[int, int | bytes] = {}
        for number, value in _fields(message):
            if number == 7:
                raise InvalidBundle("sliced variables are not supported")
            values[number] = value

        shape = []
        for number, dim in _fields(_as_bytes(values.get(2, b""))):
            if number == 3 and dim:
                raise InvalidBundle("variable of unknown rank")
            if number == 2:
                size = dict(_fields(_as_bytes(dim))).get(1, 0)
                shape.append(int(size) if isinstance(size, int) else 0)

        return cls(
            dtype=_as_int(values.get(1, 0)),
            shape=tuple(shape),
            shard=_as_int(values.get(3, 0)),
            offset=_as_int(values.get(4, 0)),
            size=_as_int(values.get(5, 0)),
        )


def _as_bytes(value: int | bytes) -> bytes:
    if not isinstance(value, bytes):
        raise InvalidBundle("expected a message")
    return value


def _as_int(value: int | bytes) -> int:
    if not isinstance(value, int):
        raise InvalidBundle("expected a varint")
    return value


def _strings(content: bytes, count: int) -> np.ndarray:
    """Strings of a tensor, as bytes.

    They are written as their lengths in varints, a CRC, then the strings.
    """
    lengths, position = [], 0
    for _ in range(count):
        length, position = _varint(content, position)
        lengths.append(length)
    position += 4  # CRC of the lengths

    strings = np.empty(count, dtype=object)
    for i, length in enumerate(lengths):
        strings[i] = content[position : position + length]
        position += length
    return strings


def read_bundle(index: bytes, data: bytes) -> dict[str, np.ndarray]:
    """Variables of a checkpoint of TensorFlow written in one shard.

    Args:
        index: Content of the file `<prefix>.index`.
        data: Content of the file `<prefix>.data-00000-of-00001`.

    Returns:
        Value of each variable by its name in the checkpoint, as
        "model/layer/w/.ATTRIBUTES/VARIABLE_VALUE". A variable of strings is
        an array of bytes objects (dtype object): they are not always text.
        The header of the bundle is not a variable.

    Raises:
        InvalidBundle: If the files are not a tensor bundle, or use a feature
            which is not read: compression, several shards, slices, a type
            other than numbers, booleans and strings.

    A small bundle written by TensorFlow is read in
    tests/models/test_tensor_bundle.py.
    """
    variables = {}
    for name, message in _table(index).items():
        if not name:  # the BundleHeaderProto
            continue
        entry = _Entry.parse(message)
        if entry.shard != 0:
            raise InvalidBundle("bundles of several shards are not supported")
        if entry.offset + entry.size > len(data):
            raise InvalidBundle(f"{name} is outside of the data")
        content = data[entry.offset : entry.offset + entry.size]
        count = int(np.prod(entry.shape, dtype=np.int64))

        if entry.dtype == DT_STRING:
            variables[name] = _strings(content, count).reshape(entry.shape)
        elif entry.dtype in DTYPES:
            dtype = DTYPES[entry.dtype]
            if entry.size != count * dtype.itemsize:
                raise InvalidBundle(f"{name} has {entry.size} bytes for {entry.shape}")
            variables[name] = (
                np.frombuffer(content, dtype=dtype).reshape(entry.shape).copy()
            )
        else:
            raise InvalidBundle(f"{name} has the unsupported type {entry.dtype}")
    return variables
