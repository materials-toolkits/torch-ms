# Derived from e3nn (https://github.com/e3nn/e3nn), version 0.5.6, Copyright (c)
# 2020, The Regents of the University of California, through Lawrence Berkeley
# National Laboratory, EPFL, Free University of Berlin and Kostiantyn
# Lapchevskyi, MIT license (see LICENSE in this directory): the irreducible
# representations, the Wigner 3j symbols, the linear layers, the tensor
# products and the gates of e3nn.o3 and e3nn.nn.
#
# Changes: rewritten with torch alone, without code generation, opt_einsum or
# torch.fx. Only what the pretrained models of torchms use is kept: the
# normalizations "component" and "element", the connection modes "uvu" and
# "uvw" of the tensor products, gates of activations normalized by a constant.
"""Equivariant operations of e3nn, written with torch.

Features of an atom which rotate with the structure are a list of
irreducible representations of O(3), each one repeated: "32x0e+8x1o" are 32
scalars and 8 vectors, 32 + 24 values. A representation of degree l and parity
p has 2l+1 values, in the order of the spherical harmonics of e3nn
(torchms.models.layers.basis.spherical_harmonics). The layers here mix these
features without breaking the equivariance:

* Linear mixes the channels of each representation;
* TensorProduct couples two features with Wigner 3j symbols;
* Gate applies an activation to the scalars and multiplies the other
  representations by activated scalars.

Their weights are flat vectors laid out as e3nn lays them out, so that the
weights of a model trained with e3nn load as they are.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import nn

from torchms.models.layers.basis import clebsch_gordan


@dataclass(frozen=True, order=True)
class Irrep:
    """Irreducible representation of O(3): a degree l and a parity.

    Ordered as e3nn orders them: by degree, the odd one first.

    Examples:
        >>> Irrep.parse("2e"), Irrep.parse("1o").dim
        (Irrep(l=2, p=1), 3)
        >>> [str(ir) for ir in Irrep.parse("1o") * Irrep.parse("1o")]
        ['0e', '1e', '2e']
    """

    l: int
    p: int

    @classmethod
    def parse(cls, name: str) -> Irrep:
        """Representation of a name: "0e", "1o"."""
        match = re.fullmatch(r"(\d+)([eo])", name.strip())
        if match is None:
            raise ValueError(f"not an irreducible representation: {name!r}")
        return cls(int(match.group(1)), 1 if match.group(2) == "e" else -1)

    @property
    def dim(self) -> int:
        """Number of values, 2l+1."""
        return 2 * self.l + 1

    def __str__(self) -> str:
        return f"{self.l}{'e' if self.p == 1 else 'o'}"

    def __mul__(self, other: Irrep) -> tuple[Irrep, ...]:
        """Representations in the product of two: |l1 - l2| to l1 + l2."""
        return tuple(
            Irrep(l, self.p * other.p)
            for l in range(abs(self.l - other.l), self.l + other.l + 1)
        )


@dataclass(frozen=True)
class Irreps:
    """List of representations, each one repeated: "32x0e+8x1o".

    Examples:
        >>> irreps = Irreps.parse("32x0e+8x1o")
        >>> irreps.dim, irreps.num_irreps, str(irreps)
        (56, 40, '32x0e+8x1o')
        >>> str(Irreps.spherical_harmonics(2))
        '1x0e+1x1o+1x2e'
    """

    terms: tuple[tuple[int, Irrep], ...]

    @classmethod
    def parse(cls, name: str) -> Irreps:
        """Representations of a name, "32x0e+8x1o"; "" is no representation."""
        terms = []
        for term in name.split("+"):
            if not term.strip():
                continue
            mul, _, irrep = term.strip().rpartition("x")
            terms.append((int(mul) if mul else 1, Irrep.parse(irrep)))
        return cls(tuple(terms))

    @classmethod
    def spherical_harmonics(cls, max_degree: int, parity: bool = True) -> Irreps:
        """Representations of the spherical harmonics up to a degree.

        Args:
            max_degree: Largest degree l.
            parity: Whether the harmonics of odd degrees are odd, as they are;
                a model may declare all of them even, invariant under the
                inversion.

        Examples:
            >>> str(Irreps.spherical_harmonics(1, parity=False))
            '1x0e+1x1e'
        """
        return cls(
            tuple(
                (1, Irrep(l, (-1) ** l if parity else 1)) for l in range(max_degree + 1)
            )
        )

    def __str__(self) -> str:
        return "+".join(f"{mul}x{irrep}" for mul, irrep in self.terms)

    def __len__(self) -> int:
        return len(self.terms)

    def __iter__(self) -> Iterator[tuple[int, Irrep]]:
        return iter(self.terms)

    def __getitem__(self, index: int) -> tuple[int, Irrep]:
        return self.terms[index]

    def __contains__(self, irrep: object) -> bool:
        return any(irrep == ir for _, ir in self.terms)

    @property
    def dim(self) -> int:
        """Number of values."""
        return sum(mul * irrep.dim for mul, irrep in self.terms)

    @property
    def num_irreps(self) -> int:
        """Number of representations, with their repetitions."""
        return sum(mul for mul, _ in self.terms)

    def slices(self) -> list[slice]:
        """Values of each term in a vector of the features."""
        slices, start = [], 0
        for mul, irrep in self.terms:
            slices.append(slice(start, start + mul * irrep.dim))
            start += mul * irrep.dim
        return slices

    def sort(self) -> tuple[Irreps, tuple[int, ...]]:
        """Terms sorted by representation, and the new place of each term.

        Examples:
            >>> irreps, places = Irreps.parse("4x1o+2x0e+1x1o").sort()
            >>> str(irreps), places
            ('2x0e+4x1o+1x1o', (1, 0, 2))
        """
        order = sorted(range(len(self.terms)), key=lambda i: (self.terms[i][1], i))
        places = [0] * len(order)
        for place, index in enumerate(order):
            places[index] = place
        return Irreps(tuple(self.terms[i] for i in order)), tuple(places)

    def simplify(self) -> Irreps:
        """Consecutive terms of the same representation merged.

        Examples:
            >>> str(Irreps.parse("2x0e+3x0e+1x1o").simplify())
            '5x0e+1x1o'
        """
        terms: list[tuple[int, Irrep]] = []
        for mul, irrep in self.terms:
            if terms and terms[-1][1] == irrep:
                terms[-1] = (terms[-1][0] + mul, irrep)
            elif mul > 0:
                terms.append((mul, irrep))
        return Irreps(tuple(terms))


def _real_to_complex(degree: int) -> np.ndarray:
    """Change of basis of e3nn from real to complex harmonics.

    change_basis_real_to_complex of e3nn.
    """
    sqrt2 = math.sqrt(2.0)
    matrix = np.zeros((2 * degree + 1, 2 * degree + 1), dtype=complex)
    for m in range(-degree, 0):
        matrix[degree + m, degree - m] = 1 / sqrt2
        matrix[degree + m, degree + m] = -1j / sqrt2
    matrix[degree, degree] = 1
    for m in range(1, degree + 1):
        matrix[degree + m, degree + m] = (-1) ** m / sqrt2
        matrix[degree + m, degree - m] = 1j * (-1) ** m / sqrt2
    return (-1j) ** degree * matrix


@functools.lru_cache(maxsize=None)
def _wigner_3j(l1: int, l2: int, l3: int) -> np.ndarray:
    coefficients = np.einsum(
        "ij,kl,mn,ikn->jlm",
        _real_to_complex(l1),
        _real_to_complex(l2),
        np.conj(_real_to_complex(l3).T),
        clebsch_gordan(l1, l2, l3).transpose(1, 2, 0),
    )
    if np.abs(coefficients.imag).max() > 1e-10:
        raise ValueError(f"complex symbols for ({l1}, {l2}, {l3})")

    real = coefficients.real
    return real / np.linalg.norm(real)


def wigner_3j(l1: int, l2: int, l3: int) -> Float[torch.Tensor, "a b c"]:
    """Wigner 3j symbols of e3nn, in double precision.

    The tensor C which couples representations of degrees l1 and l2 into one
    of degree l3, in the basis of the harmonics of e3nn: invariant when the
    three are rotated together, of norm 1.

    Examples:
        >>> c = wigner_3j(1, 1, 0)
        >>> c.shape, round(float(c.norm()), 6)
        (torch.Size([3, 3, 1]), 1.0)
        >>> torch.allclose(c[:, :, 0], torch.eye(3, dtype=torch.float64) / 3**0.5)
        True
    """
    if not abs(l1 - l2) <= l3 <= l1 + l2:
        raise ValueError(f"({l1}, {l2}, {l3}) do not form a triangle")
    return torch.from_numpy(_wigner_3j(l1, l2, l3).copy())


@dataclass(frozen=True)
class Instruction:
    """Path of a tensor product: which terms are coupled, and how.

    Args:
        i_in1: Term of the first input.
        i_in2: Term of the second input.
        i_out: Term of the output.
        mode: "uvu", the channels of the first input kept, or "uvw", every
            channel of both mixed into every channel of the output.
        has_weight: Whether the path has weights.
    """

    i_in1: int
    i_in2: int
    i_out: int
    mode: str
    has_weight: bool = True


class Linear(nn.Module):
    """Linear layer of e3nn: the channels of each representation are mixed.

    Every term of the input is mixed into every term of the output of the
    same representation, divided by the square root of the number of channels
    which go to it (normalization "element"). The weights of the paths, of
    shape (mul_in, mul_out), are one flat vector, in the order of the input
    terms, then of the output terms.

    Examples:
        >>> linear = Linear(Irreps.parse("4x0e+2x1o"), Irreps.parse("3x0e+1x1o"))
        >>> linear.weight.shape
        torch.Size([14])
        >>> linear(torch.randn(5, 10)).shape
        torch.Size([5, 6])
    """

    def __init__(self, irreps_in: Irreps, irreps_out: Irreps):
        super().__init__()
        self.irreps_in, self.irreps_out = irreps_in, irreps_out
        paths = [
            (i_in, i_out)
            for i_in, (_, ir_in) in enumerate(irreps_in)
            for i_out, (_, ir_out) in enumerate(irreps_out)
            if ir_in == ir_out
        ]
        fan_in = {
            i_out: sum(irreps_in[i][0] for i, o in paths if o == i_out)
            for _, i_out in paths
        }
        self.paths = [(i_in, i_out, fan_in[i_out] ** -0.5) for i_in, i_out in paths]
        numel = sum(irreps_in[i][0] * irreps_out[o][0] for i, o in paths)
        self.weight = nn.Parameter(torch.randn(numel))

    def forward(
        self, x: Float[torch.Tensor, "n dim_in"]
    ) -> Float[torch.Tensor, "n dim_out"]:
        """Mixed channels of each representation."""
        slices_in = self.irreps_in.slices()
        outputs: list[torch.Tensor | None] = [None] * len(self.irreps_out)
        offset = 0
        for i_in, i_out, alpha in self.paths:
            mul_in, irrep = self.irreps_in[i_in]
            mul_out = self.irreps_out[i_out][0]
            weight = self.weight[offset : offset + mul_in * mul_out]
            offset += mul_in * mul_out
            block = x[:, slices_in[i_in]].reshape(len(x), mul_in, irrep.dim)
            mixed = torch.einsum(
                "nui,uw->nwi", block, weight.view(mul_in, mul_out) * alpha
            )
            previous = outputs[i_out]
            outputs[i_out] = mixed if previous is None else previous + mixed

        return _concatenate(outputs, self.irreps_out, x)


def _concatenate(
    outputs: Sequence[torch.Tensor | None], irreps: Irreps, like: torch.Tensor
) -> torch.Tensor:
    """Blocks (n, mul, dim) of the terms concatenated, zero for the missing ones."""
    n = like.shape[0]
    blocks = [
        (
            block.reshape(n, mul * irrep.dim)
            if block is not None
            else like.new_zeros(n, mul * irrep.dim)
        )
        for block, (mul, irrep) in zip(outputs, irreps)
    ]
    return torch.cat(blocks, dim=-1) if blocks else like.new_zeros(n, 0)


class TensorProduct(nn.Module):
    """Tensor product of e3nn of two features, along some paths.

    Each path couples a term of each input into a term of the output with the
    Wigner 3j symbols, times sqrt(dim of the output / number of products
    which go to the output term): normalizations "component" and "element".
    The weights of the paths, (mul1, mul2) for "uvu" and (mul1, mul2, mul_out)
    for "uvw", are one flat vector, in the order of the paths.

    Args:
        irreps_in1: Representations of the first input.
        irreps_in2: Representations of the second input.
        irreps_out: Representations of the output.
        instructions: The paths.
        internal_weights: Whether the weights are a parameter of the layer,
            shared by every sample, or given to forward, one set per sample.

    Examples:
        >>> sh = Irreps.spherical_harmonics(1)
        >>> product = TensorProduct(
        ...     Irreps.parse("4x0e"), sh, Irreps.parse("4x0e+4x1o"),
        ...     [Instruction(0, 0, 0, "uvu"), Instruction(0, 1, 1, "uvu")],
        ...     internal_weights=False,
        ... )
        >>> product.weight_numel
        8
        >>> product(torch.randn(3, 4), torch.randn(3, 4), torch.randn(3, 8)).shape
        torch.Size([3, 16])
    """

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        irreps_in1: Irreps,
        irreps_in2: Irreps,
        irreps_out: Irreps,
        instructions: Sequence[Instruction],
        internal_weights: bool,
    ):
        super().__init__()
        self.irreps_in1, self.irreps_in2 = irreps_in1, irreps_in2
        self.irreps_out = irreps_out
        self.instructions = tuple(instructions)

        def num_elements(ins: Instruction) -> int:
            if ins.mode == "uvw":
                return irreps_in1[ins.i_in1][0] * irreps_in2[ins.i_in2][0]
            if ins.mode == "uvu":
                return irreps_in2[ins.i_in2][0]
            raise ValueError(f"unsupported connection mode {ins.mode!r}")

        self.alphas = []
        self.shapes: list[tuple[int, ...]] = []
        for ins in self.instructions:
            fan_in = sum(
                num_elements(other)
                for other in self.instructions
                if other.i_out == ins.i_out
            )
            alpha = irreps_out[ins.i_out][1].dim / fan_in if fan_in > 0 else 1.0
            self.alphas.append(math.sqrt(alpha))
            mul1, mul2 = irreps_in1[ins.i_in1][0], irreps_in2[ins.i_in2][0]
            shape = (mul1, mul2, irreps_out[ins.i_out][0])
            self.shapes.append(shape if ins.mode == "uvw" else shape[:2])

            degrees = (
                irreps_in1[ins.i_in1][1].l,
                irreps_in2[ins.i_in2][1].l,
                irreps_out[ins.i_out][1].l,
            )
            name = f"w3j_{degrees[0]}_{degrees[1]}_{degrees[2]}"
            if not hasattr(self, name):
                # in double precision, rounded to the precision of the inputs
                self.register_buffer(name, wigner_3j(*degrees), persistent=False)

        self.weight_numel = sum(
            math.prod(shape)
            for shape, ins in zip(self.shapes, self.instructions)
            if ins.has_weight
        )
        self.weight = (
            nn.Parameter(torch.randn(self.weight_numel)) if internal_weights else None
        )

    # pylint: disable-next=too-many-locals
    def forward(
        self,
        x1: Float[torch.Tensor, "n dim1"],
        x2: Float[torch.Tensor, "n dim2"],
        weight: Float[torch.Tensor, "n weights"] | None = None,
    ) -> Float[torch.Tensor, "n dim_out"]:
        """Coupled features.

        Args:
            x1: First input.
            x2: Second input.
            weight: Weights of each sample, without internal weights.
        """
        if self.weight is not None:
            weight = self.weight
        assert weight is not None, "the weights of each sample are needed"
        shared = weight.dim() == 1
        slices1, slices2 = self.irreps_in1.slices(), self.irreps_in2.slices()
        n = len(x1)

        outputs: list[torch.Tensor | None] = [None] * len(self.irreps_out)
        offset = 0
        for ins, alpha, shape in zip(self.instructions, self.alphas, self.shapes):
            mul1, ir1 = self.irreps_in1[ins.i_in1]
            mul2, ir2 = self.irreps_in2[ins.i_in2]
            ir_out = self.irreps_out[ins.i_out][1]
            w3j = getattr(self, f"w3j_{ir1.l}_{ir2.l}_{ir_out.l}").to(x1.dtype)

            numel = math.prod(shape)
            path = weight[..., offset : offset + numel]
            offset += numel
            path = path.reshape(shape if shared else (n, *shape)) * alpha

            a = x1[:, slices1[ins.i_in1]].reshape(n, mul1, ir1.dim)
            b = x2[:, slices2[ins.i_in2]].reshape(n, mul2, ir2.dim)
            # the second input with the symbols first: it is the smaller one
            bw = torch.einsum("ijk,nvj->nvik", w3j, b)
            if ins.mode == "uvu":
                equation = "uv,nui,nvik->nuk" if shared else "nuv,nui,nvik->nuk"
            else:
                equation = "uvw,nui,nvik->nwk" if shared else "nuvw,nui,nvik->nwk"
            coupled = torch.einsum(equation, path, a, bw)

            previous = outputs[ins.i_out]
            outputs[ins.i_out] = coupled if previous is None else previous + coupled

        return _concatenate(outputs, self.irreps_out, x1)


class Gate(nn.Module):
    """Gate of e3nn: scalars activated, the other representations scaled.

    Each representation which is not a scalar is multiplied by an activated
    scalar, its gate.

    The input is the scalars, then the gates, one scalar per gated
    representation, then the gated representations. The activation is SiLU
    times a constant, which normalizes its second moment (normalize2mom of
    e3nn).

    Examples:
        >>> gate = Gate(Irreps.parse("2x0e"), Irreps.parse("1x1o"), 1.6791767923989418)
        >>> gate(torch.randn(4, 6)).shape
        torch.Size([4, 5])
    """

    gate_index: torch.Tensor

    def __init__(self, irreps_scalars: Irreps, irreps_gated: Irreps, constant: float):
        super().__init__()
        self.num_scalars = irreps_scalars.dim
        self.num_gates = irreps_gated.num_irreps
        self.constant = constant
        # gate of each value of the gated representations
        index = [
            start + u
            for start, (mul, irrep) in zip(
                np.cumsum([0] + [mul for mul, _ in irreps_gated.terms]),
                irreps_gated.terms,
            )
            for u in range(mul)
            for _ in range(irrep.dim)
        ]
        self.register_buffer(
            "gate_index", torch.tensor(index, dtype=torch.long), persistent=False
        )

    def forward(
        self, x: Float[torch.Tensor, "n dim_in"]
    ) -> Float[torch.Tensor, "n dim_out"]:
        """Activated scalars, then the gated representations."""
        scalars = self.constant * F.silu(x[:, : self.num_scalars])
        if self.num_gates == 0:
            return scalars

        start = self.num_scalars + self.num_gates
        gates = self.constant * F.silu(x[:, self.num_scalars : start])
        gated = x[:, start:] * gates[:, self.gate_index]

        return torch.cat([scalars, gated], dim=-1)
