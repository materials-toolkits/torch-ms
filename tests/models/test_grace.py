"""Tests for the rewrite of the energy prediction of GRACE-2L-OAM-L.

tests/references/reference_grace.py ran tensorpotential 0.6.2.2 with the same
weights and wrote tests/data/grace_reference.npz (energies, graphs and the
intermediates of the first structure) and tests/data/grace_couplings.npz (the
tables of its products, built with sympy and pandas).
"""

import copy

import numpy as np
import pytest
import torch

from helpers.models import predict
from helpers.references import load_reference
from helpers.references import reference_structures as orb_structures
from helpers.structures import generator, make_batch, make_structures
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
from torchms.models.grace import GRACE, Config, InvalidWeights
from torchms.models.grace import couplings
from torchms.models.grace.model import chebyshev_basis
from torchms.models.layers.basis import polynomial_cutoff, real_spherical_harmonics

NAME = "grace-2l-oam-l"

# products of four sums of 42 channels with 637 functions, in double precision
pytestmark = pytest.mark.timeout(60)


def test_pinned_checkpoints(tmp_path):
    assert set(weights.CHECKPOINTS["grace"]) == {NAME}
    (checkpoint,) = weights.CHECKPOINTS["grace"][NAME]
    assert checkpoint.url.startswith("https://huggingface.co/")
    assert "/resolve/main/" not in checkpoint.url
    assert len(checkpoint.sha256) == 64
    assert weights.checkpoint_paths("grace", NAME, tmp_path)[0] == (
        tmp_path / "grace" / "GRACE-2L-OMAT-large-ft-AM-checkpoint.tar.gz"
    )


def test_chebyshev_basis():
    distance = torch.linspace(0.1, 7.0, 70, dtype=torch.float64)
    basis = chebyshev_basis(distance, 6.0, 10, p=16)

    x = 2.0 * (1.0 - np.abs(1.0 - distance.numpy() / 6.0)) - 1.0
    polynomials = np.polynomial.chebyshev.chebvander(x, 10)[:, 1:]
    envelope = polynomial_cutoff(distance, 6.0, p=16).numpy()

    np.testing.assert_allclose(
        basis.numpy(), polynomials * envelope[:, None], atol=1e-12
    )
    assert (basis[distance >= 6.0] == 0.0).all()


# the tables of the products, against the ones of tensorpotential


def assert_same_coupling(coupling: couplings.Coupling, name: str, tables) -> None:
    assert coupling.left_index.tolist() == tables[f"{name}.left"].tolist(), name
    assert coupling.right_index.tolist() == tables[f"{name}.right"].tolist(), name
    assert coupling.output.tolist() == tables[f"{name}.output"].tolist(), name
    np.testing.assert_allclose(
        coupling.coefficients, tables[f"{name}.cg"], atol=1e-15, err_msg=name
    )
    assert_same_functions(coupling.functions, name, tables)


def assert_same_functions(functions: couplings.Functions, name: str, tables) -> None:
    assert [f.degree for f in functions] == tables[f"{name}.l"].tolist(), name
    assert [f.order for f in functions] == tables[f"{name}.m"].tolist(), name
    assert [f.parity for f in functions] == tables[f"{name}.parity"].tolist(), name


def test_couplings_match_tensorpotential():
    tables = load_reference("grace_couplings.npz").numpy()
    built = Config.load().model.tables()

    for name in ("AA", "AAA", "AAAA", "YI", "BB", "BBB", "BBBB"):
        assert_same_coupling(getattr(built, name), name, tables)

    # AA2 and BB2 have the tables of AA1 and BB1
    for name, collection in [
        ("A1", built.A1),
        ("AA1", built.AA1),
        ("AA2", built.AA1),
        ("B1", built.B1),
        ("BB1", built.BB1),
        ("BB2", built.BB1),
    ]:
        assert collection.left_group.tolist() == tables[f"{name}.left_tile"].tolist()
        assert collection.target.tolist() == tables[f"{name}.collect_to"].tolist()
        assert (
            collection.right_index.tolist() == tables[f"{name}.collect_from"].tolist()
        )
        assert collection.right_group.tolist() == tables[f"{name}.right_tile"].tolist()
        np.testing.assert_allclose(collection.norm, tables[f"{name}.norm"], rtol=1e-15)

    reductions = {
        "I1": ("A", "AA", "AAA", "AAAA"),
        "I": ("I1",),
        "rho": ("A", "AA", "AAA", "AAAA"),
        "B": ("YI", "B0"),
        "I2": ("B", "BB", "BBB", "BBBB"),
    }
    for name, inputs in reductions.items():
        reduction = getattr(built, name)
        assert_same_functions(reduction.functions, name, tables)
        for origin, terms in zip(inputs, reduction.inputs, strict=True):
            prefix = f"{name}.{origin}"
            assert terms.index.tolist() == tables[f"{prefix}.collect"].tolist()
            assert terms.group.tolist() == tables[f"{prefix}.tile"].tolist()
            assert terms.target.tolist() == tables[f"{prefix}.target"].tolist()


def test_symmetric_products_merge_the_pairs():
    # the product of features with themselves sums (a, b) and (b, a)
    product = Config.load().model.tables().AA
    pairs = list(zip(product.left_index.tolist(), product.right_index.tolist()))

    assert all(a >= b for a, b in pairs)
    assert len(set(zip(pairs, product.output.tolist()))) == len(pairs)


# the model with random weights


@pytest.fixture(scope="module")
def random_model() -> GRACE:
    torch.manual_seed(0)
    return GRACE().eval().requires_grad_(False)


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
    with pytest.raises(ValueError, match=r"apply GRACE.transform\(\)"):
        random_model(make_batch())


def test_batch_equals_single(random_model):
    alone = torch.cat(
        [predict(random_model, structure) for structure in make_structures()]
    )

    assert torch.allclose(predict(random_model, make_batch()), alone, rtol=1e-10)


@pytest.mark.parametrize(
    "transform",
    [AtomPermutation, LatticeRotation, AtomTranslation, LatticeBasisChange],
)
def test_invariances(random_model, transform):
    batch = make_batch()
    augmented = transform(generator=generator())(batch)

    # the structures are in single precision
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


# loading of the weights


def checkpoint_of(model: GRACE) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Variables of a checkpoint of tensorpotential and model.yaml, for a model."""
    config = Config.load()
    upstream, elements = config.upstream, config.model.elements

    def variable(name: str) -> str:
        return (
            upstream.variable_prefix + name.replace(".", "/") + upstream.variable_suffix
        )

    variables = {
        variable(name): values.numpy() for name, values in model.state_dict().items()
    }
    variables[variable("Z.element_map_symbols")] = np.array(
        [symbol.encode() for symbol in elements], dtype=object
    )
    variables[variable("Z.element_map_index")] = np.arange(
        len(elements), dtype=np.int32
    )
    variables[variable("RadialBasis.basis_function.rc")] = np.array(6.0)
    variables["step/.ATTRIBUTES/VARIABLE_VALUE"] = np.array(0, dtype=np.int32)

    instructions = copy.deepcopy(upstream.instructions)
    instructions["Z"]["element_map"] = {symbol: i for i, symbol in enumerate(elements)}

    return variables, instructions


def test_load_pretrained_reproduces_the_model(random_model):
    variables, instructions = checkpoint_of(random_model)

    other = GRACE()
    other.load_pretrained(variables, instructions)
    other.eval()

    with torch.no_grad():
        assert torch.equal(
            predict(other, make_batch()), predict(random_model, make_batch())
        )


def test_load_pretrained_checks_the_instructions(random_model):
    variables, instructions = checkpoint_of(random_model)
    model = GRACE()

    other = copy.deepcopy(instructions)
    other["AAA"]["Lmax"] = 4
    with pytest.raises(InvalidWeights, match="AAA has other arguments"):
        model.load_pretrained(variables, other)

    other = {**instructions, "ZBL": {"__cls__": "ZBLPotential"}}
    with pytest.raises(InvalidWeights, match=r"another model: \['ZBL'\]"):
        model.load_pretrained(variables, other)

    other = copy.deepcopy(instructions)
    other["Z"]["element_map"] = {"H": 0}
    with pytest.raises(InvalidWeights, match="other elements"):
        model.load_pretrained(variables, other)


def test_load_pretrained_checks_the_variables(random_model):
    variables, instructions = checkpoint_of(random_model)
    model = GRACE()
    prefix, suffix = "model/instructions/", "/.ATTRIBUTES/VARIABLE_VALUE"

    radius = {**variables, f"{prefix}RadialBasis/basis_function/rc{suffix}": 5.0}
    with pytest.raises(InvalidWeights, match="radius"):
        model.load_pretrained(radius, instructions)

    symbols = variables[f"{prefix}Z/element_map_symbols{suffix}"][::-1].copy()
    reordered = {**variables, f"{prefix}Z/element_map_symbols{suffix}": symbols}
    with pytest.raises(InvalidWeights, match="other elements"):
        model.load_pretrained(reordered, instructions)

    missing = dict(variables)
    del missing[f"{prefix}I2/reducing_BBBB{suffix}"]
    with pytest.raises(InvalidWeights, match="Missing"):
        model.load_pretrained(missing, instructions)

    shape = {**variables, f"{prefix}A1/w_left{suffix}": np.zeros((42, 42, 6))}
    with pytest.raises(InvalidWeights, match="size mismatch"):
        model.load_pretrained(shape, instructions)

    unknown = {**variables, f"{prefix}ZBL/w{suffix}": np.zeros(2)}
    with pytest.raises(InvalidWeights, match="Unexpected"):
        model.load_pretrained(unknown, instructions)


# the pretrained model against tensorpotential


@pytest.fixture(scope="module")
def pretrained() -> GRACE:
    return load_pretrained(GRACE, "grace", NAME)


def test_pretrained_matches_tensorpotential(pretrained):
    """Energies of tensorpotential 0.6.2.2, computed once outside of the project."""
    structures = pretrained.transform()(orb_structures())
    data = load_reference("grace_reference.npz").numpy()

    graph, bonds = pretrained.bonds(structures)
    lengths = graph.aggregate_edges_to_structures(bonds.norm(dim=-1))
    assert graph.num_edges.tolist() == data["num_edges"].tolist()
    np.testing.assert_allclose(lengths.numpy(), data["sum_lengths"], rtol=1e-6)

    with torch.no_grad():
        energy = pretrained(structures).numpy()
    error = np.abs(energy - data["energy"]) / structures.num_atoms.numpy()

    # 2e-10 eV per atom measured: both compute in double precision
    assert error.max() < 1e-9


def test_pretrained_intermediates_match_tensorpotential(pretrained):
    """Outputs of the instructions of tensorpotential for the first structure."""
    data = load_reference("grace_reference.npz").numpy()

    # geometry of the bonds tensorpotential recorded
    bonds = torch.from_numpy(data["first.bond_vector"])
    lengths = (bonds.square().sum(dim=-1) + 1e-10).sqrt()
    basis = chebyshev_basis(lengths, 6.0, 10, p=16)
    np.testing.assert_allclose(basis.numpy(), data["first.RadialBasis"], atol=1e-12)
    # tensorpotential divides by sqrt(r^2 + 1e-10), here by r
    harmonics = real_spherical_harmonics(bonds, 4)
    np.testing.assert_allclose(harmonics.numpy(), data["first.Y"], atol=1e-9)
    with torch.no_grad():
        radial = pretrained.R(torch.from_numpy(data["first.RadialBasis"]))
    np.testing.assert_allclose(radial.numpy(), data["first.R"], atol=1e-10)

    # features of the atoms, in the same order
    names = ["A", "I1", "I", "rho", "I_nl_LN", "B0", "YI", "B", "I2", "I_0_LN"]
    outputs = {}
    hooks = [
        getattr(pretrained, name).register_forward_hook(
            lambda _, __, output, name=name: outputs.setdefault(name, output)
        )
        for name in names
    ]
    try:
        with torch.no_grad():
            predict(pretrained, orb_structures([0]))
    finally:
        for hook in hooks:
            hook.remove()

    for name in names:
        expected = data[f"first.{name}"]
        scale = max(np.abs(expected).max(), 1.0)
        np.testing.assert_allclose(
            outputs[name].numpy(), expected, atol=1e-9 * scale, err_msg=name
        )


def test_pretrained_invariances(pretrained):
    batch = make_batch()
    for transform in (AtomPermutation, LatticeRotation, LatticeBasisChange):
        augmented = transform(generator=generator())(batch)
        assert torch.allclose(
            predict(pretrained, augmented), predict(pretrained, batch), rtol=1e-6
        )
