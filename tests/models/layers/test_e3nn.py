"""The equivariant layers of torchms.models.layers.e3nn against e3nn.

tests/references/reference_nequip.py recorded from e3nn 0.5.6 its Wigner 3j
symbols up to l = 4, its spherical harmonics of a few vectors, and what the
e3nn modules of NequIP-OAM-XL received and returned on a crystal of one atom
(tests/data/layers/nequip_e3nn.npz). Each layer of the pretrained NequIP of
torchms is given the recorded inputs and compared with the recorded outputs.
Without weights, the layers are checked to be equivariant.
"""

from __future__ import annotations

import pytest
import torch

from helpers.compare import assert_close
from helpers.references import Reference, load_reference
from helpers.weights import pretrained as load_pretrained
from torchms.data.augmentation import random_orthogonal
from torchms.models.layers.basis import spherical_harmonics
from torchms.models.layers.e3nn import (
    Gate,
    Instruction,
    Irreps,
    Linear,
    TensorProduct,
    wigner_3j,
)
from torchms.models.nequip import NequIP

# loading a package of 260 MB
pytestmark = pytest.mark.timeout(60)


@pytest.fixture(scope="module")
def recorded() -> Reference:
    return load_reference("layers/nequip_e3nn.npz")


def generator(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_wigner_3j_matches_e3nn(recorded):
    count = 0
    for key, expected in recorded.arrays.items():
        if key.startswith("w3j_"):
            l1, l2, l3 = (int(degree) for degree in key.split("_")[1:])
            assert_close(wigner_3j(l1, l2, l3), expected, rtol=1e-12, name=key)
            count += 1
    assert count == 85

    with pytest.raises(ValueError, match="triangle"):
        wigner_3j(1, 1, 3)


def test_spherical_harmonics_match_e3nn(recorded):
    harmonics = spherical_harmonics(recorded["sh_vectors"], max_degree=4)

    assert_close(harmonics, recorded["sh"], rtol=1e-12)
    # up to l = 3, the closed form of the default degree
    assert_close(spherical_harmonics(recorded["sh_vectors"]), recorded["sh"][:, :16])


# equivariance, with random weights


def rotation_of(irreps: Irreps, rotation: torch.Tensor) -> torch.Tensor:
    """Matrix rotating the features of some representations.

    The matrix of a degree is the one which rotates its harmonics, solved from
    the harmonics of random directions and of the rotated ones.
    """
    directions = torch.randn(200, 3, dtype=torch.float64, generator=generator(5))
    max_degree = max(irrep.l for _, irrep in irreps)
    before = spherical_harmonics(directions, max_degree)
    after = spherical_harmonics(directions @ rotation.T, max_degree)

    blocks = []
    for mul, irrep in irreps:
        degree = slice(irrep.l**2, (irrep.l + 1) ** 2)
        matrix = torch.linalg.lstsq(before[:, degree], after[:, degree]).solution.T
        blocks += [matrix] * mul
    return torch.block_diag(*blocks)


@pytest.fixture(scope="module")
def rotation() -> torch.Tensor:
    """A random rotation, orthonormal in double precision."""
    matrix = random_orthogonal(1, torch.device("cpu"), generator())[0].double()
    q, r = torch.linalg.qr(matrix)
    return q * torch.sign(torch.diagonal(r))


def assert_equivariant(layer, inputs, irreps_in, irreps_out, rotation) -> None:
    """f(R x) = R f(x), for the first input rotated and the others invariant."""
    first, *rest = inputs
    with torch.no_grad():
        rotated = layer(first @ rotation_of(irreps_in, rotation).T, *rest)
        expected = layer(first, *rest) @ rotation_of(irreps_out, rotation).T
    assert_close(rotated, expected, rtol=1e-10)


def test_linear_is_equivariant(rotation):
    irreps_in = Irreps.parse("4x0e+3x1o+2x2e+2x4e")
    irreps_out = Irreps.parse("2x0e+5x1o+1x2e+2x3o")
    linear = Linear(irreps_in, irreps_out).double()
    x = torch.randn(6, irreps_in.dim, dtype=torch.float64, generator=generator(1))

    assert linear.weight.numel() == 4 * 2 + 3 * 5 + 2 * 1
    assert_equivariant(linear, [x], irreps_in, irreps_out, rotation)
    # the third output term has no input of its representation: it is zero
    assert linear(x)[:, -14:].abs().max() == 0.0


def test_tensor_product_is_equivariant(rotation):
    irreps_in = Irreps.parse("3x0e+2x1o+2x2e")
    harmonics = Irreps.spherical_harmonics(2)
    # "uvu": each output term has the channels of its input term, as in nequip
    terms, paths = [], []
    for i, (mul, a) in enumerate(irreps_in):
        for j, (_, b) in enumerate(harmonics):
            for c in a * b:
                if c in irreps_in:
                    paths.append(Instruction(i, j, len(terms), "uvu"))
                    terms.append((mul, c))
    irreps_out = Irreps(tuple(terms))
    product = TensorProduct(
        irreps_in, harmonics, irreps_out, paths, internal_weights=False
    ).double()
    x = torch.randn(5, irreps_in.dim, dtype=torch.float64, generator=generator(2))
    direction = torch.randn(5, 3, dtype=torch.float64, generator=generator(3))
    weights = torch.randn(
        5, product.weight_numel, dtype=torch.float64, generator=generator(4)
    )

    # both inputs rotated: the features and the direction of the harmonics
    with torch.no_grad():
        rotated = product(
            x @ rotation_of(irreps_in, rotation).T,
            spherical_harmonics(direction @ rotation.T, 2),
            weights,
        )
        expected = (
            product(x, spherical_harmonics(direction, 2), weights)
            @ rotation_of(irreps_out, rotation).T
        )
    assert_close(rotated, expected, rtol=1e-10)


def test_self_connection_is_equivariant(rotation):
    irreps_in = Irreps.parse("3x0e+2x1o+2x2e")
    attributes = Irreps.parse("4x0e")
    paths = [
        Instruction(i, 0, k, "uvw")
        for i, (_, a) in enumerate(irreps_in)
        for k, (_, c) in enumerate(irreps_in)
        if a == c
    ]
    product = TensorProduct(
        irreps_in, attributes, irreps_in, paths, internal_weights=True
    ).double()
    x = torch.randn(5, irreps_in.dim, dtype=torch.float64, generator=generator(2))
    y = torch.randn(5, 4, dtype=torch.float64, generator=generator(3))

    assert_equivariant(product, [x, y], irreps_in, irreps_in, rotation)


def test_gate_is_equivariant(rotation):
    scalars, gated = Irreps.parse("3x0e"), Irreps.parse("2x1o+1x2e")
    gate = Gate(scalars, gated, 1.6791767923989418)
    irreps_in = Irreps.parse("6x0e+2x1o+1x2e")
    x = torch.randn(4, irreps_in.dim, dtype=torch.float64, generator=generator(6))

    assert_equivariant(
        gate, [x], irreps_in, Irreps(scalars.terms + gated.terms), rotation
    )


# the layers of the pretrained NequIP-OAM-XL against e3nn


@pytest.fixture(scope="module")
def nequip() -> NequIP:
    return load_pretrained(NequIP, "nequip", "nequip-oam-xl")


LAYERS = {
    "layer1_convnet.conv.linear_1": ("features",),
    "layer1_convnet.conv.edge_mlp": ("x",),
    "layer1_convnet.conv.tp_scatter.tp": ("x", "y", "weight"),
    "layer1_convnet.conv.linear_2": ("features",),
    "layer1_convnet.conv.sc": ("x", "y"),
    "layer1_convnet.equivariant_nonlin": ("features",),
    "layer5_convnet.conv.linear_2": ("features",),
    "layer5_convnet.conv.sc": ("x", "y"),
}


@pytest.mark.parametrize("name", LAYERS)
def test_pretrained_layer_matches_e3nn(nequip, recorded, name):
    call = recorded.call(name)
    layer = nequip.get_submodule(name)
    with torch.no_grad():
        output = layer(*(call.input(argument) for argument in LAYERS[name]))

    assert_close(output, call.output(), name=name)


def test_pretrained_layer_test_fails_on_another_weight(nequip, recorded):
    call = recorded.call("layer1_convnet.conv.linear_2")
    layer = nequip.get_submodule("layer1_convnet.conv.linear_2")
    features = call.input("features")
    # the weight from the largest scalar to the first output scalar (the
    # first path, 544 x 544 weights)
    largest = int(features[0, :544].abs().argmax())
    with torch.no_grad():
        changed = layer.weight.clone()
        changed[largest * 544] += 1e-3
        original, layer.weight.data = layer.weight.data, changed
        try:
            output = layer(features)
        finally:
            layer.weight.data = original

    with pytest.raises(AssertionError, match="largest difference"):
        assert_close(output, call.output())
