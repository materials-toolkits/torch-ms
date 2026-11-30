"""Reference energies of NequIP-OAM S, M, L and XL, to check the rewrite of torchms.

Run once, outside of the environment of the project, which does not depend on
nequip or e3nn, with the versions the package of the weights was built with:

    uv run --isolated --no-project --python 3.11 --with nequip==0.15.0 \\
        --with e3nn==0.5.6 --with torch==2.7.0 \\
        --extra-index-url https://download.pytorch.org/whl/cpu \\
        --index-strategy unsafe-best-match \\
        python tests/references/reference_nequip.py [DIRECTORY]

The packages of the weights are downloaded, or read from the directory given
(NequIP-OAM-XL-0.1.nequip.zip...). The structures are the ones of
tests/data/orb_reference.npz. Written:

* tests/data/nequip_reference.npz: energies and graphs of XL and, for the
  first structure, its features after each layer; the energies and graphs of
  S, M and L, under "s.", "m." and "l.";
* tests/data/layers/nequip_e3nn.npz: what the e3nn modules of the second layer
  receive and return on a small structure (LayerRecorder), the Wigner 3j
  symbols of e3nn up to l = 4 and its spherical harmonics of a few vectors.

Read by tests/models/test_nequip.py and tests/models/layers/test_e3nn.py.
"""

import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from e3nn import o3
from nequip.ase import NequIPCalculator
from nequip.data import from_ase

sys.path.insert(0, str(Path(__file__).resolve().parent))

# pylint: disable=wrong-import-position
from _reference_layers import LayerRecorder

DATA = Path(__file__).resolve().parent.parent / "data"
URL = "https://zenodo.org/records/18775904/files/NequIP-OAM-{}-0.1.nequip.zip"
SHA256 = {
    "S": "63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa",
    "M": "3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328",
    "L": "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f",
    "XL": "99c3799b28026f1ecf66c413292038a27a0749d4d4d7cd0b3a642f2e68df9e9c",
}

# structure of 26 edges whose layers are recorded
LAYER_STRUCTURE = 5
LAYERS = [
    "layer1_convnet.conv.linear_1",
    "layer1_convnet.conv.edge_mlp",
    "layer1_convnet.conv.tp_scatter.tp",
    "layer1_convnet.conv.linear_2",
    "layer1_convnet.conv.sc",
    "layer1_convnet.equivariant_nonlin",
    "layer5_convnet.conv.linear_2",
    "layer5_convnet.conv.sc",
]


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


_TORCH_LOAD = torch.load


def _load_on_cpu(*args, **kwargs):
    """torch.load with the storages on the CPU when no device is given.

    The package of L was written on a GPU: the code e3nn generated for its
    layers is saved with storages on CUDA, which nequip loads with torch.load
    and no device. Only where the storages go changes.
    """
    kwargs.setdefault("map_location", "cpu")
    return _TORCH_LOAD(*args, **kwargs)


def load_calculator(path: Path, size: str) -> NequIPCalculator:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256[size]
    torch.load = _load_on_cpu
    try:
        return NequIPCalculator._from_saved_model(  # pylint: disable=protected-access
            str(path), device="cpu", chemical_symbols=None
        )
    finally:
        torch.load = _TORCH_LOAD


def prepare(calculator: NequIPCalculator, atoms: Atoms) -> dict:
    data = from_ase(atoms)
    for transform in calculator.transforms:
        data = transform(data)
    return data


def record_features(func: torch.nn.Module) -> dict:
    """Wrap the modules of the network to keep a field of their output dict."""
    fields = {
        "type_embed": "node_attrs",
        "per_atom_energy_readout": "atomic_energy",
        "per_type_energy_scale_shift": "atomic_energy",
        "pair_potential": "atomic_energy",
        **{f"layer{i}_convnet": "node_features" for i in range(6)},
    }
    kept: dict = {}
    for name, field in fields.items():
        module = getattr(func, name)
        forward = module.forward

        def wrapped(data, forward=forward, name=name, field=field):
            out = forward(data)
            kept.setdefault(name, out[field].detach().clone().double().numpy())
            return out

        module.forward = wrapped
    return kept


def e3nn_values() -> dict:
    """Wigner 3j symbols up to l = 4 and spherical harmonics, as e3nn computes them."""
    values = {}
    for l1 in range(5):
        for l2 in range(5):
            for l3 in range(abs(l1 - l2), min(l1 + l2, 8) + 1):
                values[f"w3j_{l1}_{l2}_{l3}"] = o3.wigner_3j(
                    l1, l2, l3, dtype=torch.float64
                ).numpy()
    vectors = torch.randn(
        20, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    values["sh_vectors"] = vectors.numpy()
    values["sh"] = o3.spherical_harmonics(
        list(range(5)), vectors, normalize=True, normalization="component"
    ).numpy()
    return values


def run(calculator: NequIPCalculator, record: bool) -> tuple[dict, dict]:
    """Energies and graphs of the structures; the features and layers recorded."""
    model = calculator.model
    func = model.model.func
    features = record_features(func) if record else {}

    energy, atomic_energy, num_edges, sum_lengths = [], [], [], []
    first: dict = {}
    layers: dict = {}
    for i, atoms in enumerate(load_structures()):
        data = prepare(calculator, atoms)
        recorder = (
            LayerRecorder(func, LAYERS) if record and i == LAYER_STRUCTURE else None
        )
        out = model(data)
        if recorder is not None:
            layers = recorder.arrays()
            recorder.remove()

        num_edges.append(int(out["edge_index"].shape[1]))
        sum_lengths.append(float(out["edge_lengths"].sum()))
        energy.append(float(out["total_energy"].detach().double().sum()))
        atomic_energy.append(out["atomic_energy"].detach().double().view(-1).numpy())

        if record and i == 0:
            first = {f"first.{name}": value for name, value in features.items()}
            for key in ("edge_index", "edge_cell_shift", "edge_vectors"):
                first[f"first.{key}"] = out[key].detach().numpy()
            for key in ("edge_attrs", "edge_embedding", "edge_cutoff"):
                first[f"first.{key}"] = out[key].detach().double().numpy()
        features.clear()

    results = {
        "energy": np.array(energy, dtype=np.float64),
        "atomic_energy": np.concatenate(atomic_energy),
        "num_edges": np.array(num_edges),
        "sum_lengths": np.array(sum_lengths, dtype=np.float64),
        **first,
    }
    print("edges", num_edges)
    print("energy", np.array(energy).round(3))
    return results, layers


def main():
    arrays, layers = {}, {}
    with tempfile.TemporaryDirectory() as directory:
        for size in ("S", "M", "L", "XL"):
            name = f"NequIP-OAM-{size}-0.1.nequip.zip"
            if len(sys.argv) > 1:
                path = Path(sys.argv[1]) / name
            else:
                path = Path(directory) / name
                urllib.request.urlretrieve(URL.format(size), path)
            print(size)
            results, recorded = run(load_calculator(path, size), record=size == "XL")
            if size == "XL":
                arrays.update(results)
                layers = recorded
            else:
                arrays.update({f"{size.lower()}.{k}": v for k, v in results.items()})

    np.savez(DATA / "nequip_reference.npz", **arrays)
    (DATA / "layers").mkdir(exist_ok=True)
    np.savez(DATA / "layers" / "nequip_e3nn.npz", **layers, **e3nn_values())


if __name__ == "__main__":
    main()
