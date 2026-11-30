"""Reference energies of GRACE-2L-OAM-L, to check the rewrite of torchms.

Run once, outside of the environment of the project, which does not depend on
tensorpotential or TensorFlow:

    uv run --isolated --no-project --python 3.11 \
        --with tensorpotential==0.6.2.2 --with tensorflow-cpu==2.21.0 \
        --with tf_keras python tests/references/reference_grace.py

The archive of the weights is downloaded, or read from the path given as the
first argument. The structures are the ones of tests/data/orb_reference.npz.
Two files are written, read by tests/models/test_grace.py:

* tests/data/grace_reference.npz: energies, graphs and intermediates;
* tests/data/grace_couplings.npz: the tables of indices and Clebsch-Gordan
  coefficients of each instruction, which tensorpotential builds with sympy
  and pandas and the rewrite builds itself.
"""

import hashlib
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
from ase import Atoms
from tensorpotential.data.databuilder import GeometricalDataBuilder
from tensorpotential.instructions.base import load_instructions
from tensorpotential.tpmodel import TPModel, execute_instructions

DATA = Path(__file__).resolve().parent.parent / "data"
URL = (
    "https://huggingface.co/AMS-ICAMS-RUB/grace-foundation-models/resolve/"
    "9b5fcdf4c84c3e9aae637697aea52c35a4654041/checkpoints/"
    "GRACE-2L-OMAT-large-ft-AM-checkpoint.tar.gz"
)
SHA256 = "036b44a92aca8553b33c031b66de24df4aabc31d9af71752a3fe239538f341b2"
DIRECTORY = "GRACE-2L-OMAT-large-ft-AM"

# intermediates saved for the first structure, to locate a difference
INTERMEDIATES = (
    "RadialBasis",
    "Y",
    "R",
    "A",
    "I1",
    "I",
    "rho",
    "I_nl_LN",
    "B0",
    "YI",
    "B",
    "I2",
    "I_0_LN",
)
NUM_BONDS = 12  # bonds of the first structure whose intermediates are saved

PRODUCTS = ("AA", "AAA", "AAAA", "BB", "BBB", "BBBB")
COLLECTORS = ("A1", "AA1", "AA2", "B1", "BB1", "BB2")
REDUCTIONS = ("I1", "I", "rho", "B", "I2")


def load_structures() -> list[Atoms]:
    data = np.load(DATA / "orb_reference.npz")
    ptr = np.concatenate([[0], np.cumsum(data["num_atoms"])])

    return [
        Atoms(
            numbers=data["z"][ptr[i] : ptr[i + 1]],
            scaled_positions=data["x"][ptr[i] : ptr[i + 1]].astype(np.float64),
            cell=data["lattice"][i].astype(np.float64),
            pbc=True,
        )
        for i in range(len(data["num_atoms"]))
    ]


def load_model(archive: Path) -> dict:
    """Instructions of the model with the weights of the archive, in double precision."""
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA256

    with tempfile.TemporaryDirectory() as directory:
        with tarfile.open(archive) as files:
            files.extractall(directory, filter="data")
        path = Path(directory) / DIRECTORY

        instructions = load_instructions(str(path / "model.yaml"))
        model = TPModel(instructions)
        model.build(param_dtype=tf.float64)
        status = tf.train.Checkpoint(model=model).restore(str(path / "checkpoint"))
        status.expect_partial()

    return instructions


def coupling_tables(instructions: dict) -> dict[str, np.ndarray]:
    """Indices and coefficients of the instructions, built by tensorpotential."""
    tables = {}

    def functions(name, meta):
        tables[f"{name}.l"] = meta["l"].to_numpy()
        tables[f"{name}.m"] = meta["m"].to_numpy()
        tables[f"{name}.parity"] = meta["parity"].to_numpy()

    for name in PRODUCTS:
        product = instructions[name]
        functions(name, product.coupling_meta_data)
        tables[f"{name}.left"] = product.left_ind.numpy()
        tables[f"{name}.right"] = product.right_ind.numpy()
        tables[f"{name}.cg"] = product.cg.numpy().reshape(-1)
        tables[f"{name}.output"] = product.m_sum_ind.numpy()

    message = instructions["YI"]
    functions("YI", message.coupling_meta_data)
    tables["YI.left"] = message.lr_inds.numpy()[:, 0]
    tables["YI.right"] = message.lr_inds.numpy()[:, 1]
    tables["YI.cg"] = message.cg.numpy().reshape(-1)
    tables["YI.output"] = message.m_sum_ind.numpy()

    for name in COLLECTORS:
        collector = instructions[name]
        tables[f"{name}.left_tile"] = collector.w_tile_left.numpy()
        tables[f"{name}.collect_to"] = collector.collect_to.numpy()
        tables[f"{name}.collect_from"] = collector.collect_from.numpy()
        tables[f"{name}.right_tile"] = collector.w_tile_right.numpy()
        tables[f"{name}.norm"] = np.asarray(collector.norm_map)

    for name in REDUCTIONS:
        reduction = instructions[name]
        functions(name, reduction.coupling_meta_data)
        for origin, collection in reduction.collector.items():
            prefix = f"{name}.{origin}"
            tables[f"{prefix}.collect"] = np.asarray(collection["func_collect_ind"])
            tables[f"{prefix}.tile"] = collection["w_l_tile"].numpy()
            tables[f"{prefix}.target"] = collection["total_sum_ind"].numpy()[:, 0]

    return tables


def main():
    with tempfile.TemporaryDirectory() as directory:
        if len(sys.argv) > 1:
            archive = Path(sys.argv[1])
        else:
            archive = Path(directory) / "grace.tar.gz"
            urllib.request.urlretrieve(URL, archive)
        instructions = load_model(archive)

    radius = float(instructions["RadialBasis"].get_cutoff())
    symbols = [s.decode() for s in instructions["Z"].element_map_symbols.numpy()]
    index = instructions["Z"].element_map_index.numpy()
    builder = GeometricalDataBuilder(
        elements_map=dict(zip(symbols, index)), cutoff=radius, float_dtype="float64"
    )

    energy, atomic_energy, num_edges, sum_lengths = [], [], [], []
    intermediates = {}
    for i, atoms in enumerate(load_structures()):
        data = builder.join_to_batch([builder.extract_from_ase_atoms(atoms)])
        inputs = {key: tf.convert_to_tensor(value) for key, value in data.items()}
        execute_instructions(inputs, instructions)

        lengths = inputs["BondLength"].numpy()[:, 0]
        # an atom without neighbour is given one beyond the radius, which
        # does not contribute: it is not an edge of the graph
        real = lengths < radius
        num_edges.append(int(real.sum()))
        sum_lengths.append(float(lengths[real].sum()))

        per_atom = inputs["atomic_energy"].numpy()[:, 0]
        atomic_energy.append(per_atom)
        energy.append(per_atom.sum())

        if i == 0:
            for name in INTERMEDIATES:
                values = inputs[name].numpy()
                if name in ("RadialBasis", "Y", "R"):
                    values = values[:NUM_BONDS]
                intermediates[name] = values
            intermediates["bond_vector"] = inputs["bond_vector"].numpy()[:NUM_BONDS]
            intermediates["ind_i"] = inputs["ind_i"].numpy()[:NUM_BONDS]
            intermediates["ind_j"] = inputs["ind_j"].numpy()[:NUM_BONDS]

    np.savez(
        DATA / "grace_reference.npz",
        energy=np.array(energy, dtype=np.float64),
        atomic_energy=np.concatenate(atomic_energy).astype(np.float64),
        num_edges=np.array(num_edges),
        sum_lengths=np.array(sum_lengths, dtype=np.float64),
        **{f"first.{name}": value for name, value in intermediates.items()},
    )
    np.savez(DATA / "grace_couplings.npz", **coupling_tables(instructions))
    print("edges", num_edges)
    print("energy", np.array(energy).round(3))


if __name__ == "__main__":
    main()
