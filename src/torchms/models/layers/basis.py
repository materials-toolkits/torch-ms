# polynomial_cutoff, spherical_harmonics and BesselBasis are derived from
# orb-models (https://github.com/orbital-materials/orb-models), Copyright 2024
# Orbital Materials, Inc., licensed under the Apache License, Version 2.0 (see
# models/orb/LICENSE). They were moved here from models/orb/model.py.
# Spherical harmonics come from e3nn (https://github.com/e3nn/e3nn, MIT
# License), through orb-models.
#
# spherical_bessel_roots, spherical_bessel, legendre and SphericalBesselBasis
# are derived from matgl (https://github.com/materialsvirtuallab/matgl),
# Copyright (c) 2022, Materials Virtual Lab, BSD 3-Clause license (see
# models/m3gnet/LICENSE). They were moved here from
# models/m3gnet/model.py. The roots are found here by bisection, where matgl
# stores a table of them.
#
# reciprocal_fourier is derived from CrystalFlow
# (https://github.com/ixsluo/CrystalFlow), Copyright (c) 2024 Xiaoshan Luo, MIT
# license (see models/crystalflow/LICENSE).
#
# SmoothBesselBasis is derived from MatterSim
# (https://github.com/microsoft/mattersim), Copyright (c) Microsoft Corporation,
# MIT license (see models/mattersim/LICENSE).
#
# periodic_fourier and sinusoidal_embedding are derived from DiffCSP
# (https://github.com/jiaor17/DiffCSP), Copyright (c) 2023 Rui Jiao, MIT
# license (see models/diffcsp/LICENSE).
"""Bases of the distances, of the angles and of the directions of the models."""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, Int
from torch import nn

# Largest degree l of spherical_harmonics written out degree by degree, and of
# gaunt_coefficients. It is what these functions implement, not a setting:
# spherical_harmonics of a higher degree come from a recurrence instead.
MAX_DEGREE = 3

NUM_HARMONICS = (MAX_DEGREE + 1) ** 2

# degree l of each of the spherical harmonics of spherical_harmonics
DEGREES = tuple(
    degree for degree in range(MAX_DEGREE + 1) for _ in range(2 * degree + 1)
)


def polynomial_cutoff(
    distance: Float[torch.Tensor, "n"], radius: Float[torch.Tensor, "n"] | float, p: int
) -> Float[torch.Tensor, "n"]:
    """Smooth envelope going from 1 at a distance of 0 to 0 at the radius.

    Its first and second derivatives are zero at the radius. It is zero after.

    Examples:
        >>> distance = torch.tensor([0.0, 3.0, 6.0, 7.0])
        >>> polynomial_cutoff(distance, 6.0, p=4)
        tensor([1.0000, 0.6562, 0.0000, 0.0000])
    """
    ratio = distance / radius
    envelope = (
        1.0
        - ((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(ratio, p)
        + p * (p + 2.0) * torch.pow(ratio, p + 1)
        - (p * (p + 1.0) / 2.0) * torch.pow(ratio, p + 2)
    )
    return torch.where(distance < radius, envelope, torch.zeros_like(envelope))


def spherical_harmonics(
    vectors: Float[torch.Tensor, "n 3"], max_degree: int = MAX_DEGREE
) -> Float[torch.Tensor, "n harmonics"]:
    """Real spherical harmonics up to l = max_degree of the direction of vectors.

    Convention of e3nn with the "component" normalization: the 2l+1 harmonics
    of a degree l have a squared norm of 2l+1 for any direction. A vector of
    length zero gives the harmonics of the zero vector.

    Up to l = 3 they are written out, as e3nn writes them; above, they are
    real_spherical_harmonics of the vector (z, x, y), the same functions.

    Args:
        vectors: Vectors, normalized here.
        max_degree: Largest degree l, 3 by default.

    Examples:
        >>> harmonics = spherical_harmonics(torch.tensor([[0.0, 2.0, 0.0]]))
        >>> harmonics[0, :4]
        tensor([1.0000, 0.0000, 1.7321, 0.0000])
        >>> harmonics[0, 1:4].square().sum(), harmonics[0, 4:9].square().sum()
        (tensor(3.), tensor(5.))
    """
    if max_degree > MAX_DEGREE:
        return real_spherical_harmonics(vectors[..., [2, 0, 1]], max_degree)

    x, y, z = F.normalize(vectors, dim=-1).unbind(dim=-1)

    y2 = y.pow(2)
    x2z2 = x.pow(2) + z.pow(2)

    sh_2_0 = math.sqrt(3.0) * x * z
    sh_2_4 = math.sqrt(3.0) / 2.0 * (z.pow(2) - x.pow(2))

    degree_0 = torch.ones_like(x).unsqueeze(-1)
    degree_1 = torch.stack([x, y, z], dim=-1)
    degree_2 = torch.stack(
        [
            sh_2_0,
            math.sqrt(3.0) * x * y,
            y2 - 0.5 * x2z2,
            math.sqrt(3.0) * y * z,
            sh_2_4,
        ],
        dim=-1,
    )
    degree_3 = torch.stack(
        [
            math.sqrt(5.0 / 6.0) * (sh_2_0 * z + sh_2_4 * x),
            math.sqrt(5.0) * sh_2_0 * y,
            math.sqrt(3.0 / 8.0) * (4.0 * y2 - x2z2) * x,
            0.5 * y * (2.0 * y2 - 3.0 * x2z2),
            math.sqrt(3.0 / 8.0) * z * (4.0 * y2 - x2z2),
            math.sqrt(5.0) * sh_2_4 * y,
            math.sqrt(5.0 / 6.0) * (sh_2_4 * z - sh_2_0 * x),
        ],
        dim=-1,
    )

    harmonics = torch.cat(
        [
            degree_0,
            math.sqrt(3.0) * degree_1,
            math.sqrt(5.0) * degree_2,
            math.sqrt(7.0) * degree_3,
        ],
        dim=-1,
    )
    return harmonics[..., : (max_degree + 1) ** 2]


def real_spherical_harmonics(
    vectors: Float[torch.Tensor, "n 3"], max_degree: int
) -> Float[torch.Tensor, "n harmonics"]:
    """Real spherical harmonics of the direction of vectors, of any degree.

    The usual real harmonics, with z as polar axis, without the phase of
    Condon and Shortley: for m > 0 the harmonic of m varies as cos(m phi),
    the one of -m as sin(m phi). They are ordered by degree l, then by m from
    -l to l, and normalized as the ones of spherical_harmonics: the 2l+1
    harmonics of a degree have a squared norm of 2l+1, the integral
    normalization times sqrt(4 pi).

    They are the harmonics of e3nn in another basis: spherical_harmonics of a
    vector (x, y, z), up to l = 3, are these harmonics of (z, x, y).

    Args:
        vectors: Vectors, normalized here.
        max_degree: Largest degree l.

    Returns:
        (max_degree + 1)^2 harmonics of each vector.

    Examples:
        >>> harmonics = real_spherical_harmonics(torch.tensor([[0.0, 0.0, 2.0]]), 4)
        >>> harmonics.shape
        torch.Size([1, 25])
        >>> harmonics[0, :4]  # l = 1 is (y, z, x)
        tensor([1.0000, 0.0000, 1.7321, 0.0000])
        >>> harmonics[0, 16:25].square().sum()  # squared norm of l = 4
        tensor(9.)
    """
    x, y, z = F.normalize(vectors, dim=-1).unbind(dim=-1)

    # cos(m phi) sin^m(theta) and sin(m phi) sin^m(theta): real and imaginary
    # parts of (x + iy)^m
    cosines, sines = [torch.ones_like(x)], [torch.zeros_like(x)]
    for _ in range(max_degree):
        cosine, sine = cosines[-1], sines[-1]
        cosines.append(cosine * x - sine * y)
        sines.append(sine * x + cosine * y)

    # associated Legendre functions divided by sin^m(theta), by recurrence on l
    associated: dict[tuple[int, int], torch.Tensor] = {}
    for m in range(max_degree + 1):
        associated[m, m] = torch.full_like(z, float(math.prod(range(1, 2 * m, 2))))
        if m < max_degree:
            associated[m + 1, m] = (2 * m + 1) * z * associated[m, m]
        for degree in range(m + 2, max_degree + 1):
            associated[degree, m] = (
                (2 * degree - 1) * z * associated[degree - 1, m]
                - (degree + m - 1) * associated[degree - 2, m]
            ) / (degree - m)

    harmonics = []
    for degree in range(max_degree + 1):
        for m in range(-degree, degree + 1):
            order = abs(m)
            norm = math.sqrt(
                (2 * degree + 1)
                * math.factorial(degree - order)
                / math.factorial(degree + order)
            )
            if m == 0:
                harmonics.append(norm * associated[degree, 0])
            else:
                phase = cosines[order] if m > 0 else sines[order]
                harmonics.append(
                    math.sqrt(2.0) * norm * associated[degree, order] * phase
                )

    return torch.stack(harmonics, dim=-1)


def clebsch_gordan(l1: int, l2: int, l3: int) -> np.ndarray:
    """Clebsch-Gordan coefficients of complex spherical harmonics.

    <l1 m1 l2 m2 | l3 m3>, with the phase convention of Condon and Shortley,
    from the formula of Racah, in double precision.

    Args:
        l1: Degree of the first harmonics.
        l2: Degree of the second harmonics.
        l3: Degree of the coupled harmonics.

    Returns:
        Coefficients indexed by [m3 + l3, m1 + l1, m2 + l2], shape
        (2 l3 + 1, 2 l1 + 1, 2 l2 + 1), zero where m3 != m1 + m2 or when the
        degrees do not form a triangle.

    Examples:
        >>> cg = clebsch_gordan(1, 1, 0)
        >>> float(cg[0, 0, 2]), float(cg[0, 1, 1]), float(cg[0, 2, 0])  # 1/sqrt(3)
        (0.5773502691896257, -0.5773502691896257, 0.5773502691896257)
    """
    coefficients = np.zeros((2 * l3 + 1, 2 * l1 + 1, 2 * l2 + 1))
    if not abs(l1 - l2) <= l3 <= l1 + l2:
        return coefficients

    factorial = math.factorial
    triangle = (
        factorial(l1 + l2 - l3)
        * factorial(l1 - l2 + l3)
        * factorial(-l1 + l2 + l3)
        / factorial(l1 + l2 + l3 + 1)
    )
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = m1 + m2
            if abs(m3) > l3:
                continue
            prefactor = math.sqrt(
                (2 * l3 + 1)
                * triangle
                * factorial(l1 + m1)
                * factorial(l1 - m1)
                * factorial(l2 + m2)
                * factorial(l2 - m2)
                * factorial(l3 + m3)
                * factorial(l3 - m3)
            )
            total = 0.0
            for k in range(l1 + l2 - l3 + 1):
                terms = (
                    l1 + l2 - l3 - k,
                    l1 - m1 - k,
                    l2 + m2 - k,
                    l3 - l2 + m1 + k,
                    l3 - l1 - m2 + k,
                )
                if min(terms) < 0:
                    continue
                total += (-1) ** k / (
                    factorial(k) * math.prod(factorial(term) for term in terms)
                )
            coefficients[m3 + l3, m1 + l1, m2 + l2] = prefactor * total

    return coefficients


def sine_bessel(
    distance: Float[torch.Tensor, "n"],
    frequencies: Float[torch.Tensor, "num_bases"],
    prefactor: Float[torch.Tensor, ""] | float,
) -> Float[torch.Tensor, "n num_bases"]:
    """Radial basis prefactor sin(f r) / r of each frequency f, for r > 0.

    With the frequencies n pi / r_max and the prefactor sqrt(2 / r_max), the
    functions are orthonormal for the measure r^2 dr up to r_max.

    Examples:
        >>> frequencies = math.pi / 6.0 * torch.arange(1.0, 3.0)
        >>> sine_bessel(torch.tensor([3.0, 6.0]), frequencies, 1.0).round(decimals=4)
        tensor([[0.3333, -0.0000],
                [-0.0000, 0.0000]])
    """
    distance = distance.unsqueeze(-1)
    return prefactor * torch.sin(frequencies * distance) / distance


class BesselBasis(nn.Module):
    """Radial basis sqrt(2 / r_max) sin(n pi r / r_max) / r, for n = 1..num_bases.

    Its buffers are named as in orb-models: they are in its pretrained weights.
    """

    bessel_weights: torch.Tensor
    r_max: torch.Tensor
    prefactor: torch.Tensor

    def __init__(self, r_max: float, num_bases: int):
        super().__init__()
        self.register_buffer(
            "bessel_weights", math.pi / r_max * torch.arange(1.0, num_bases + 1.0)
        )
        self.register_buffer("r_max", torch.tensor(r_max))
        self.register_buffer("prefactor", torch.tensor(math.sqrt(2.0 / r_max)))

    def forward(
        self, distance: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n num_bases"]:
        return sine_bessel(distance, self.bessel_weights, self.prefactor)


def spherical_bessel(
    max_l: int, x: Float[torch.Tensor, "..."]
) -> list[Float[torch.Tensor, "..."]]:
    """Spherical Bessel functions j_0 to j_max_l, for x > 0.

    Examples:
        >>> j0, j1 = spherical_bessel(1, torch.tensor([math.pi / 2]))
        >>> j0, j1
        (tensor([0.6366]), tensor([0.4053]))
    """
    functions = [torch.sin(x) / x, torch.sin(x) / x**2 - torch.cos(x) / x]

    for degree in range(1, max_l):
        functions.append((2 * degree + 1) / x * functions[-1] - functions[-2])

    return functions[: max_l + 1]


def spherical_bessel_roots(max_l: int, max_n: int) -> np.ndarray:
    """First roots of the spherical Bessel functions j_0 to j_(max_l - 1).

    The roots of j_0 are the multiples of pi. The roots of j_l are between
    the ones of j_(l-1): each one is found by bisection, in double precision,
    all the roots of a degree at once.

    Returns:
        Roots with shape (max_l, max_n).

    Examples:
        >>> spherical_bessel_roots(2, 2).round(4)
        array([[3.1416, 6.2832],
               [4.4934, 7.7253]])
    """
    zeros = math.pi * torch.arange(1, max_l + max_n + 1, dtype=torch.float64)
    roots = [zeros[:max_n]]

    # an interval is halved until it is as narrow as double precision allows
    num_bisections = torch.finfo(torch.float64).bits

    for degree in range(1, max_l):
        low, high = zeros[:-1], zeros[1:]
        sign = torch.sign(spherical_bessel(degree, low)[degree])

        for _ in range(num_bisections):
            middle = 0.5 * (low + high)
            same_side = torch.sign(spherical_bessel(degree, middle)[degree]) == sign
            low = torch.where(same_side, middle, low)
            high = torch.where(same_side, high, middle)

        zeros = 0.5 * (low + high)
        roots.append(zeros[:max_n])

    return torch.stack(roots).numpy()


def legendre(max_l: int, x: Float[torch.Tensor, "n"]) -> Float[torch.Tensor, "n max_l"]:
    """Spherical harmonics Y_l0 of an angle from its cosine, for l < max_l.

    Examples:
        >>> legendre(3, torch.tensor([1.0, 0.0]))
        tensor([[ 0.2821,  0.4886,  0.6308],
                [ 0.2821,  0.0000, -0.3154]])
    """
    polynomials = [torch.ones_like(x), x]

    for degree in range(1, max_l - 1):
        polynomials.append(
            ((2 * degree + 1) * x * polynomials[-1] - degree * polynomials[-2])
            / (degree + 1)
        )

    return torch.stack(
        [
            math.sqrt((2 * degree + 1) / (4 * math.pi)) * polynomials[degree]
            for degree in range(max_l)
        ],
        dim=-1,
    )


class SphericalBesselBasis(nn.Module):
    """Radial basis j_l(z_ln r / r_max), with z_ln the roots of j_l.

    The functions are normalized on the sphere of radius r_max, and ordered by
    l then by n. Its buffers are named as in matgl: the cutoff is in its
    pretrained weights.

    Args:
        max_l: Number of degrees l, from 0.
        max_n: Number of roots, and of functions, per degree.
        r_max: Radius in Å, distances above it are taken at the radius.

    Examples:
        >>> basis = SphericalBesselBasis(max_l=3, max_n=3, r_max=5.0)
        >>> basis(torch.tensor([1.0, 5.0])).shape
        torch.Size([2, 9])
    """

    cutoff: torch.Tensor
    roots: torch.Tensor
    norm: torch.Tensor

    def __init__(self, max_l: int, max_n: int, r_max: float):
        super().__init__()
        self.max_l = max_l

        roots = torch.tensor(spherical_bessel_roots(max_l, max_n), dtype=torch.float64)
        next_degree = torch.stack(
            [
                spherical_bessel(max_l, roots[degree])[degree + 1]
                for degree in range(max_l)
            ]
        )

        self.register_buffer("cutoff", torch.tensor(r_max))
        self.register_buffer("roots", roots.float(), persistent=False)
        self.register_buffer(
            "norm",
            (math.sqrt(2.0 / r_max**3) / next_degree.abs()).float(),
            persistent=False,
        )

    def forward(
        self, distance: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n max_l*max_n"]:
        scaled = (distance.clamp(max=self.cutoff) / self.cutoff).unsqueeze(-1)

        return torch.cat(
            [
                spherical_bessel(self.max_l, scaled * self.roots[degree])[degree]
                * self.norm[degree]
                for degree in range(self.max_l)
            ],
            dim=1,
        )


class SmoothBesselBasis(nn.Module):
    """Smooth radial basis of Kocer, Mason and Erturk (arXiv:1907.02374).

    Orthogonal functions g_n of a distance, combinations of sin(x) / x at
    (n + 1) pi r / r_max and (n + 2) pi r / r_max, whose value and first two
    derivatives are zero at r_max. Its buffers are named as in MatterSim,
    which stores them in its weights.

    Args:
        r_max: Radius in Å.
        max_n: Number of functions.

    Examples:
        >>> basis = SmoothBesselBasis(r_max=5.0, max_n=4)
        >>> basis(torch.tensor([1.0, 5.0])).shape
        torch.Size([2, 4])
        >>> bool(basis(torch.tensor([5.0])).abs().max() < 1e-6)
        True
    """

    dn: torch.Tensor
    en: torch.Tensor
    fnr_weights: torch.Tensor
    n_1_pi_cutoff: torch.Tensor
    n_2_pi_cutoff: torch.Tensor
    r_max: torch.Tensor

    def __init__(self, r_max: float, max_n: int):
        super().__init__()
        self.max_n = max_n
        n = torch.arange(max_n, dtype=torch.float64).unsqueeze(0)

        fnr = (
            (-1) ** n
            * math.sqrt(2)
            * math.pi
            / r_max**1.5
            * (n + 1)
            * (n + 2)
            / torch.sqrt(2 * n**2 + 6 * n + 5)
        )
        en = n**2 * (n + 2) ** 2 / (4 * (n + 1) ** 4 + 1)
        # d_n = 1 - e_n / d_(n-1), from d_0 = 1: a recurrence over the
        # functions, not over the data
        dn = [torch.tensor(1.0, dtype=torch.float64)]
        for i in range(1, max_n):
            dn.append(1 - en[0, i] / dn[-1])

        self.register_buffer("dn", torch.stack(dn).float())
        self.register_buffer("en", en.float())
        self.register_buffer("fnr_weights", fnr.float())
        self.register_buffer("n_1_pi_cutoff", ((n + 1) * math.pi / r_max).float())
        self.register_buffer("n_2_pi_cutoff", ((n + 2) * math.pi / r_max).float())
        self.register_buffer("r_max", torch.tensor(r_max))

    def forward(
        self, distance: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n max_n"]:
        """The functions at each distance, shape (n, max_n)."""
        x_1 = distance.unsqueeze(-1) * self.n_1_pi_cutoff
        x_2 = distance.unsqueeze(-1) * self.n_2_pi_cutoff
        fnr = self.fnr_weights * (torch.sin(x_1) / x_1 + torch.sin(x_2) / x_2)

        functions = [fnr[:, 0]]
        for i in range(1, self.max_n):
            functions.append(
                1
                / torch.sqrt(self.dn[i])
                * (
                    fnr[:, i]
                    + torch.sqrt(self.en[0, i] / self.dn[i - 1]) * functions[-1]
                )
            )

        return torch.stack(functions, dim=1)


class GaussianBasis(nn.Module):
    """Gaussians exp(-gamma (value - center)^2), centered on a regular grid.

    Args:
        start: First center.
        stop: Last center.
        num_basis: Number of centers.
        gamma: Inverse of the squared width of the gaussians.

    Examples:
        >>> basis = GaussianBasis(0.0, 2.0, 3, gamma=1.0)
        >>> basis(torch.tensor([1.0]))
        tensor([[0.3679, 1.0000, 0.3679]])
    """

    centers: torch.Tensor

    def __init__(self, start: float, stop: float, num_basis: int, gamma: float):
        super().__init__()
        self.register_buffer("centers", torch.linspace(start, stop, num_basis))
        self.gamma = gamma

    def forward(
        self, value: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n num_basis"]:
        return torch.exp(-self.gamma * (value.unsqueeze(1) - self.centers) ** 2)


def periodic_fourier(
    x: Float[torch.Tensor, "n d"], num_frequencies: int
) -> Float[torch.Tensor, "n 2*d*num_frequencies"]:
    """Fourier basis of period 1: sin(2 pi k x) and cos(2 pi k x).

    The frequencies k are the whole numbers under num_frequencies. For
    fractional coordinates and their differences: the basis does not change
    when a coordinate moves by a whole number of cells.

    Args:
        x: Coordinates, shape (n, d).
        num_frequencies: Number of frequencies k, from 0.

    Returns:
        The sines then the cosines, each by coordinate then by frequency,
        shape (n, 2 d num_frequencies).

    Examples:
        >>> x = torch.tensor([[0.25, 0.5]])
        >>> periodic_fourier(x, 2).round(decimals=4) + 0.0
        tensor([[ 0.,  1.,  0.,  0.,  1.,  0.,  1., -1.]])
        >>> moved = periodic_fourier(x + 1.0, 2)
        >>> torch.allclose(moved, periodic_fourier(x, 2), atol=1e-5)
        True
    """
    frequencies = (
        2 * math.pi * torch.arange(num_frequencies, dtype=x.dtype, device=x.device)
    )
    angle = (x.unsqueeze(-1) * frequencies).reshape(
        len(x), x.shape[1] * num_frequencies
    )

    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def miller_indices(num_millers: int) -> Float[torch.Tensor, "num_millers**3 3"]:
    """Every (h, k, l) with each index from 0 to num_millers - 1, l fastest.

    Examples:
        >>> miller_indices(2)
        tensor([[0., 0., 0.],
                [0., 0., 1.],
                [0., 1., 0.],
                [0., 1., 1.],
                [1., 0., 0.],
                [1., 0., 1.],
                [1., 1., 0.],
                [1., 1., 1.]])
    """
    index = torch.arange(num_millers)

    return torch.cartesian_prod(index, index, index).float()


def reciprocal_fourier(
    x: Float[torch.Tensor, "n 3"],
    lattice: Float[torch.Tensor, "n 3 3"],
    millers: Float[torch.Tensor, "m 3"],
) -> Float[torch.Tensor, "n 2*m"]:
    """Plane waves of reciprocal vectors at fractional coordinates, as in CrystalFlow.

    cos(G r) then sin(G r), for the reciprocal vectors G = h b_0 + k b_1 +
    l b_2 of the Miller indices (h, k, l) and the position r = x L. The
    reciprocal vectors are 2 pi times the cross products of the lattice
    vectors over the volume, plus 1e-9. As G r = 2 pi (h, k, l) . x, the
    values only depend on the lattice through the rounding: they are computed
    through it, as CrystalFlow does.

    Args:
        x: Fractional coordinates of each item, a difference of two atoms.
        lattice: Lattice vectors of each item, as rows.
        millers: Miller indices, see miller_indices.

    Examples:
        >>> x = torch.tensor([[0.25, 0.0, 0.0]])
        >>> lattice = 3.0 * torch.eye(3).unsqueeze(0)
        >>> values = reciprocal_fourier(x, lattice, torch.tensor([[1.0, 0.0, 0.0]]))
        >>> values.round(decimals=4) + 0.0
        tensor([[0., 1.]])
    """
    cartesian = torch.einsum("ei,eij->ej", x, lattice)
    volume = torch.det(lattice)[:, None] + 1e-9
    vectors = [
        2 * math.pi * torch.cross(lattice[:, i], lattice[:, j], dim=1) / volume
        for i, j in ((1, 2), (2, 0), (0, 1))
    ]
    reciprocal = torch.stack(vectors, dim=1)
    waves = torch.einsum("mi,eij->emj", millers, reciprocal)
    phase = torch.einsum("emj,ej->em", waves, cartesian)

    return torch.cat([phase.cos(), phase.sin()], dim=-1)


def sinusoidal_frequencies(
    dim: int,
    max_period: float,
    *,
    endpoint: bool = True,
    device: torch.device | str | None = None,
) -> Float[torch.Tensor, "half"]:
    """Frequencies of sinusoidal_embedding: dim / 2 from 1 down to 1 / max_period.

    Args:
        dim: Size of the embedding, an even number larger than 2.
        max_period: Inverse of the lowest frequency.
        endpoint: If False, the frequencies stop one step before
            1 / max_period: the k-th one is max_period^(-2k / dim).
        device: Device of the frequencies.

    Examples:
        >>> sinusoidal_frequencies(4, 100.0)
        tensor([1.0000, 0.0100])
        >>> sinusoidal_frequencies(4, 100.0, endpoint=False)
        tensor([1.0000, 0.1000])
    """
    half = dim // 2
    rate = math.log(max_period) / (half - 1 if endpoint else half)

    return torch.exp(torch.arange(half, device=device) * -rate)


def sinusoids(
    angle: Float[torch.Tensor, "... half"],
    interleave: bool = False,
    *,
    cosine_first: bool = False,
) -> Float[torch.Tensor, "... dim"]:
    """Sines and cosines of angles, the features of sinusoidal_embedding.

    Args:
        angle: Angles, shape (..., half).
        interleave: If True, the sine and the cosine of an angle follow each
            other, as in MatterGen. Otherwise the sines come first.
        cosine_first: If True, and not interleave, the cosines come first, as
            in the embedding of the time of DiT.

    Examples:
        >>> sinusoids(torch.tensor([[0.0, 1.0]]), interleave=True)
        tensor([[0.0000, 1.0000, 0.8415, 0.5403]])
        >>> sinusoids(torch.tensor([[0.0, 1.0]]), cosine_first=True)
        tensor([[1.0000, 0.5403, 0.0000, 0.8415]])
    """
    if interleave:
        return torch.stack([angle.sin(), angle.cos()], dim=-1).flatten(-2)
    if cosine_first:
        return torch.cat([angle.cos(), angle.sin()], dim=-1)

    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def sinusoidal_embedding(
    time: Int[torch.Tensor, "n"] | Float[torch.Tensor, "n"], dim: int, max_period: float
) -> Float[torch.Tensor, "n dim"]:
    """Embedding of a time by sines and cosines of geometric frequencies.

    The positional encoding of "Attention is all you need", used for the time
    of a diffusion: sin(time f) and cos(time f) for dim / 2 frequencies f from
    1 down to 1 / max_period, see sinusoidal_frequencies.

    Args:
        time: Time of each element, shape (n,).
        dim: Size of the embedding, an even number larger than 2.
        max_period: Inverse of the lowest frequency.

    Returns:
        The sines then the cosines, shape (n, dim).

    Examples:
        >>> embedding = sinusoidal_embedding(torch.tensor([0, 1]), 4, 10000.0)
        >>> embedding
        tensor([[0.0000e+00, 0.0000e+00, 1.0000e+00, 1.0000e+00],
                [8.4147e-01, 1.0000e-04, 5.4030e-01, 1.0000e+00]])
    """
    frequencies = sinusoidal_frequencies(dim, max_period, device=time.device)

    return sinusoids(time.unsqueeze(1) * frequencies)


def mlp(input_size: int, hidden_size: int, output_size: int) -> nn.Sequential:
    """Network with one hidden layer, a normalization and SiLU activations."""
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.SiLU(),
        nn.Linear(hidden_size, output_size),
        nn.LayerNorm(output_size),
        nn.SiLU(),
    )


class AngleBasis(nn.Module):
    """Fourier basis of an angle: cos(k angle) for k < num_basis.

    With sine=True, sin(k angle) for 0 < k < num_basis is added. The sign of a
    dihedral angle changes in a mirror: its sines distinguish a crystal from
    its mirror image, its cosines do not.

    Examples:
        >>> basis = AngleBasis(3)
        >>> basis(torch.tensor([0.0, math.pi])).round()  # 1, cos, cos of twice
        tensor([[ 1.,  1.,  1.],
                [ 1., -1.,  1.]])
        >>> AngleBasis(3, sine=True).num_features
        5
    """

    frequencies: torch.Tensor

    def __init__(self, num_basis: int, sine: bool = False):
        super().__init__()
        self.sine = sine
        self.num_features = 2 * num_basis - 1 if sine else num_basis
        self.register_buffer(
            "frequencies",
            torch.arange(num_basis, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self, angle: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n num_features"]:
        phase = angle.unsqueeze(-1) * self.frequencies

        if self.sine:
            return torch.cat([torch.cos(phase), torch.sin(phase[:, 1:])], dim=-1)

        return torch.cos(phase)


@functools.lru_cache(maxsize=None)
def _gaunt() -> np.ndarray:
    """Gaunt coefficients in double precision, computed once."""
    # exact quadrature on the sphere of the products of three harmonics,
    # polynomials of degree 3 MAX_DEGREE: Gauss-Legendre in cos(theta), exact
    # up to the degree 2 n - 1, and regular in phi, exact below the degree 2 n
    n = 2 * MAX_DEGREE + 2
    cosine, weight = np.polynomial.legendre.leggauss(n)
    phi = 2.0 * math.pi * np.arange(2 * n) / (2 * n)
    sine = np.sqrt(1.0 - cosine**2)

    directions = np.stack(
        [
            sine[:, None] * np.cos(phi)[None, :],
            sine[:, None] * np.sin(phi)[None, :],
            np.broadcast_to(cosine[:, None], (n, 2 * n)),
        ],
        axis=-1,
    ).reshape(-1, 3)
    weights = np.repeat(weight / (2.0 * 2 * n), 2 * n)

    harmonics = spherical_harmonics(torch.from_numpy(directions)).numpy()

    return np.einsum("p,pi,pj,pk->ijk", weights, harmonics, harmonics, harmonics)


def gaunt_coefficients() -> Float[torch.Tensor, "16 16 16"]:
    """Mean over the sphere of the products of three spherical harmonics.

    The harmonics are the ones of spherical_harmonics, of degree l up to 3.
    The product of two functions on the sphere with coefficients a and b has
    the coefficients sum_ij G[i, j, k] a[i] b[j], up to l = 3: G couples two
    sets of harmonics to a third one. G[i, j, k] is zero unless the degrees
    of i, j and k can form a triangle and have an even sum.

    Returns:
        Coefficients, symmetric in their three indices, shape (16, 16, 16).

    Examples:
        >>> gaunt = gaunt_coefficients()
        >>> gaunt.shape
        torch.Size([16, 16, 16])
        >>> torch.allclose(gaunt[0], torch.eye(16), atol=1e-6)  # product with 1
        True
    """
    return torch.from_numpy(_gaunt()).float()
