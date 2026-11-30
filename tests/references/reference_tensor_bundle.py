"""A small checkpoint of TensorFlow, to test the reader of tensor bundles of torchms.

Run once, outside of the environment of the project, which does not depend on
TensorFlow:

    uv run --isolated --no-project --python 3.11 --with tensorflow-cpu==2.21.0 \
        python tests/references/reference_tensor_bundle.py

tf.train.Checkpoint writes tests/data/tensor_bundle/small.index and
small.data-00000-of-00001, and the values of its variables are written to
tests/data/tensor_bundle/values.npz (strings as bytes, in an array of objects
saved as a list of str). Read by tests/models/test_tensor_bundle.py.
"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

DIRECTORY = Path(__file__).resolve().parent.parent / "data" / "tensor_bundle"


class Model(tf.Module):
    """Variables of every type the reader supports, of several shapes."""

    def __init__(self):
        super().__init__()
        generator = np.random.default_rng(0)
        self.weights = tf.Variable(generator.normal(size=(3, 4)), dtype=tf.float64)
        self.single = tf.Variable(generator.normal(size=(5,)), dtype=tf.float32)
        self.half = tf.Variable([1.5, -2.0], dtype=tf.float16)
        self.index = tf.Variable([[0, 1], [2, -3]], dtype=tf.int32)
        self.count = tf.Variable(7, dtype=tf.int64)
        self.mask = tf.Variable([True, False, True], dtype=tf.bool)
        self.symbols = tf.Variable(["Ac", "Ag", "Al"], dtype=tf.string)
        self.empty = tf.Variable(np.zeros((0, 2)), dtype=tf.float64)
        self.layers = [tf.Variable([1.0, 2.0], dtype=tf.float64)]


def main():
    model = Model()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        prefix = tf.train.Checkpoint(model=model).write(f"{directory}/small")
        for suffix in (".index", ".data-00000-of-00001"):
            shutil.copy(prefix + suffix, DIRECTORY / f"small{suffix}")
        names = [name for name, _ in tf.train.list_variables(prefix)]

    values = {}
    for name in names:
        value = tf.train.load_variable(str(DIRECTORY / "small"), name)
        if isinstance(value, bytes) or (
            isinstance(value, np.ndarray) and value.dtype == object
        ):
            continue  # strings are checked by the test itself
        values[name] = np.asarray(value)
    np.savez(DIRECTORY / "values.npz", **values)
    print(sorted(names))


if __name__ == "__main__":
    main()
