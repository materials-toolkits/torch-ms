"""Tests for the rewrite of the energy prediction of NequIP-OAM-XL.

tests/references/reference_nequip.py ran nequip 0.15.0 (e3nn 0.5.6) with the
same package and wrote tests/data/nequip_reference.npz: energies, graphs and
the features of the first structure after each layer. Its layers are compared
one by one in tests/models/layers/test_e3nn.py.
"""

import copy
import dataclasses

import numpy as np
import pytest
import torch
import yaml

from helpers.compare import assert_close
from helpers.matching import permutation
from helpers.models import predict
from helpers.references import load_reference
from helpers.references import reference_structures as orb_structures
from helpers.structures import generator, make_batch, make_structures
from helpers.weights import cached_or_skip
from helpers.weights import pretrained as load_pretrained
from torchms.data import Structures
from torchms.data.augmentation import (
    AtomPermutation,
    AtomTranslation,
    LatticeBasisChange,
    LatticeRotation,
    make_supercell,
)
from torchms.models.estimator import weights
from torchms.models.estimator.reader import package_member, read_package
from torchms.models.layers.basis import spherical_harmonics
from torchms.models.nequip import Config, InvalidWeights, NequIP

NAME = "nequip-oam-xl"

# six layers of tensor products up to l = 4
pytestmark = pytest.mark.timeout(60)


SIZES = {"nequip-oam-s": "s.", "nequip-oam-m": "m.", "nequip-oam-l": "l."}


def test_pinned_checkpoints(tmp_path):
    assert set(weights.CHECKPOINTS["nequip"]) == {NAME, *SIZES}
    for name, (checkpoint,) in weights.CHECKPOINTS["nequip"].items():
        assert checkpoint.url.startswith("https://zenodo.org/records/18775904/")
        assert len(checkpoint.sha256) == 64
        size = name.rsplit("-", 1)[1].upper()
        assert weights.checkpoint_paths("nequip", name, tmp_path)[0] == (
            tmp_path / "nequip" / f"NequIP-OAM-{size}-0.1.nequip.zip"
        )


def test_networks_of_the_sizes():
    config = Config.load()
    expected = {
        "nequip-oam-s": (4.5, 2, "1x0e+1x1e", 128),
        "nequip-oam-m": (6.0, 4, "1x0e+1x1o+1x2e", 128),
        "nequip-oam-l": (6.0, 6, "1x0e+1x1o+1x2e+1x3o", 128),
        NAME: (6.0, 6, "1x0e+1x1o+1x2e+1x3o+1x4e", 320),
    }
    for name, (radius, layers, harmonics, scalars) in expected.items():
        model = NequIP.for_weights(name)
        network = model.config.model
        assert model.config.default_weights == name
        assert model.config.graph.radius == radius
        assert len(model.layers) == network.num_layers == layers
        assert str(network.harmonics()) == harmonics
        assert network.layer(layers - 1).outputs.dim == scalars
        # the graph of the size: another one for the radius of S
        assert (NequIP.transform(model.config) == NequIP.transform()) == (radius == 6.0)

    assert config.for_weights("nequip-oam-l").upstream.versions["nequip"] == "0.14.0"
    with pytest.raises(KeyError, match="no network"):
        config.for_weights("nequip-oam-xxl")


def test_layer_irreps():
    network = Config.load().model
    for layer in range(network.num_layers):
        irreps = network.layer(layer)
        # one gate per gated representation, after the scalars
        assert irreps.interaction.dim == (irreps.outputs.dim + irreps.gated.num_irreps)
        assert irreps.self_connection == (layer > 0)
    assert str(network.layer(5).outputs) == "320x0e"


# the model with random weights


@pytest.fixture(scope="module")
def random_model() -> NequIP:
    torch.manual_seed(0)
    return NequIP().eval().requires_grad_(False)


def test_model_with_random_weights(random_model):
    energy = predict(random_model, make_batch())

    assert energy.shape == (2,)
    assert energy.dtype == torch.float64
    assert energy.isfinite().all()


def test_model_unknown_element(random_model):
    # polonium is not an element of the model
    structures = Structures(
        lattice=torch.eye(3).unsqueeze(0) * 3.0, x=torch.zeros(1, 3), z=[84]
    )

    with pytest.raises(ValueError, match="not supported"):
        predict(random_model, structures)


def test_model_refuses_structures_without_graph(random_model):
    with pytest.raises(ValueError, match=r"apply NequIP.transform\(\)"):
        random_model(make_batch())


def test_batch_equals_single(random_model):
    alone = torch.cat(
        [predict(random_model, structure) for structure in make_structures()]
    )

    assert torch.allclose(predict(random_model, make_batch()), alone, rtol=1e-6)


@pytest.mark.parametrize(
    "transform",
    [AtomPermutation, LatticeRotation, AtomTranslation, LatticeBasisChange],
)
def test_invariances(random_model, transform):
    batch = make_batch()
    augmented = transform(generator=generator())(batch)

    # the network is in single precision
    assert torch.allclose(
        predict(random_model, augmented), predict(random_model, batch), rtol=1e-5
    )


def test_energy_of_a_supercell(random_model):
    batch = make_batch()
    repeat = torch.tensor([[2, 1, 1], [1, 1, 1]])
    supercell = make_supercell(batch, repeat)

    assert torch.allclose(
        predict(random_model, supercell),
        predict(random_model, batch) * repeat.prod(dim=1),
        rtol=1e-5,
    )


# loading of the package, checked on the published one


@pytest.fixture(scope="module")
def package():
    cached_or_skip("nequip", NAME)
    (path,) = weights.checkpoint_paths("nequip", NAME)
    upstream = Config.load().upstream
    model = read_package(path, upstream.pickle)

    return model, yaml.safe_load(package_member(path, upstream.metadata))


def test_load_pretrained_checks_the_metadata(package):
    model, metadata = package

    other = copy.deepcopy(metadata)
    other["versions"]["nequip"] = "0.16.0"
    with pytest.raises(InvalidWeights, match="other versions"):
        NequIP().load_pretrained(model, other)

    other = copy.deepcopy(metadata)
    other["atom_types"][0] = "D"
    with pytest.raises(InvalidWeights, match="other types"):
        NequIP().load_pretrained(model, other)


def test_load_pretrained_checks_the_modules(package):
    model, metadata = package
    func = model.attributes()["_modules"]["sole_model"].attributes()["_modules"]
    func = func["model"].attributes()["_modules"]["func"]
    children = func.attributes()["_modules"]

    # another class
    zbl = children["pair_potential"]
    children["pair_potential"] = type(
        "LennardJones", (type(zbl),), {"path": "nequip.nn.pair_potential.LennardJones"}
    )()
    children["pair_potential"].state = zbl.state
    try:
        with pytest.raises(InvalidWeights, match="pair_potential is"):
            NequIP().load_pretrained(model, metadata)
    finally:
        children["pair_potential"] = zbl

    # a module added
    children["extra"] = zbl
    try:
        with pytest.raises(InvalidWeights, match=r"another model: \['extra'\]"):
            NequIP().load_pretrained(model, metadata)
    finally:
        del children["extra"]

    # a model of other features: a configuration of other representations
    config = Config.load()
    other = dataclasses.replace(
        config,
        model=dataclasses.replace(config.model, features="320x0e+96x1o+64x2e"),
    )
    with pytest.raises(InvalidWeights, match="representations"):
        NequIP(other).load_pretrained(model, metadata)


# the pretrained model against nequip


@pytest.fixture(scope="module")
def pretrained() -> NequIP:
    return load_pretrained(NequIP, "nequip", NAME)


def test_pretrained_matches_nequip(pretrained):
    """Energies of nequip 0.15.0, computed once outside of the project."""
    structures = pretrained.transform()(orb_structures())
    data = load_reference("nequip_reference.npz").numpy()

    graph, bonds = pretrained.bonds(structures)
    lengths = graph.aggregate_edges_to_structures(bonds.norm(dim=-1))
    assert graph.num_edges.tolist() == data["num_edges"].tolist()
    np.testing.assert_allclose(lengths.numpy(), data["sum_lengths"], rtol=1e-6)

    with torch.no_grad():
        energy = pretrained(structures).numpy()
    error = np.abs(energy - data["energy"]) / structures.num_atoms.numpy()

    # 3.3e-6 eV per atom measured, in single precision: the rewrite in double
    # precision is 3.6e-6 from nequip, which is as far from the exact value
    assert error.max() < 1e-5


def test_pretrained_features_match_nequip(pretrained):
    """Features of the first structure after each layer of nequip."""
    data = load_reference("nequip_reference.npz")
    structures = pretrained.transform()(orb_structures([0]))

    names = [*pretrained.layers, "type_embed", "per_atom_energy_readout"]
    outputs = {}
    hooks = [
        pretrained.get_submodule(name).register_forward_hook(
            lambda _, __, output, name=name: outputs.setdefault(name, output)
        )
        for name in names
    ]
    try:
        with torch.no_grad():
            pretrained(structures)
    finally:
        for hook in hooks:
            hook.remove()

    for name in pretrained.layers + ["type_embed"]:
        assert_close(outputs[name], data[f"first.{name}"], name=name)
    assert_close(
        outputs["per_atom_energy_readout"],
        data["first.per_atom_energy_readout"][:, 0],
        name="read-out",
    )


def test_pretrained_edges_match_nequip(pretrained):
    """Harmonics and embedding of the edges of the first structure."""
    data = load_reference("nequip_reference.npz")
    structures = pretrained.transform()(orb_structures([0]))
    graph, bonds = pretrained.bonds(structures)

    # an edge of nequip goes from its centre (index 0) to its neighbour, the
    # neighbour moved by its shift: the receiver and the sender here
    expected = torch.cat(
        [data["first.edge_index"].T, data["first.edge_cell_shift"].round().long()],
        dim=1,
    )
    found = torch.cat(
        [
            torch.stack([graph.receivers, graph.senders], dim=1),
            -graph.edge_shift.round().long(),
        ],
        dim=1,
    )
    index = permutation(found, expected)

    assert_close(bonds[index], data["first.edge_vectors"], rtol=1e-12)
    max_degree = pretrained.config.model.max_degree
    harmonics = spherical_harmonics(bonds[index], max_degree).float()
    assert_close(harmonics, data["first.edge_attrs"], name="harmonics")


@pytest.mark.parametrize("name", SIZES)
def test_pretrained_sizes_match_nequip(name):
    """Energies of the other sizes, computed by nequip 0.15.0 (L packaged by 0.14.0)."""
    model = load_pretrained(NequIP, "nequip", name)
    prefix = SIZES[name]
    data = load_reference("nequip_reference.npz").numpy()
    # the graph of the size: 4.5 Å for S
    structures = NequIP.transform(model.config)(orb_structures())

    assert structures.graph.num_edges.tolist() == data[prefix + "num_edges"].tolist()
    with torch.no_grad():
        energy = model(structures).numpy()
    error = np.abs(energy - data[prefix + "energy"]) / structures.num_atoms.numpy()

    # 4.5e-6 to 4.9e-6 eV per atom measured, in single precision: the rewrite
    # in double precision is 5.3e-6 to 6.7e-6 from nequip
    assert error.max() < 1e-5


def test_pretrained_invariances(pretrained):
    batch = make_batch()
    for transform in (AtomPermutation, LatticeRotation, LatticeBasisChange):
        augmented = transform(generator=generator())(batch)
        assert torch.allclose(
            predict(pretrained, augmented), predict(pretrained, batch), rtol=1e-6
        )
