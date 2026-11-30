# Derived from tensorpotential (https://github.com/ICAMS/grace-tensorpotential),
# Copyright (c) ICAMS, Ruhr University Bochum / ACEworks GmbH, Academic
# Software Licence (see LICENSE in this directory): functions/couplings.py and
# the tables built by instructions/compute.py and instructions/base.py.
#
# Changes (2026-11-30): rewritten with the standard library and numpy, without
# pandas and sympy. The tables of normalization and of excluded couplings are
# values of config.yaml. Only the options used by GRACE-2L are kept.
"""Which functions of an atom GRACE couples, and with which coefficients.

The features of an atom in GRACE are lists of functions, each one with a
degree l, an order m, a parity and a history: how it was coupled from the
harmonics, "((1,1)2,1)" for two functions of l = 1 coupled to l = 2 and then
with a third of l = 1. A product couples every pair of a function of the left
factor and one of the right factor to the degrees allowed by the triangle
rule and by the list of kept parities, with real Clebsch-Gordan coefficients.
The order of the functions, which the weights depend on, is the one of
tensorpotential: groups sorted by their keys as pandas sorts them, results
sorted by (l, parity, history, m).

Everything here is computed once, in Python, when a model is built.
"""

from __future__ import annotations

import functools
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Hashable, Iterable, Mapping, Sequence

import numpy as np

from torchms.models.layers.basis import clebsch_gordan

if TYPE_CHECKING:
    from torchms.models.grace.config import NetworkConfig, ProductConfig

Parity = tuple[int, int]

# coefficients below this are zero, as in tensorpotential
ZERO = 1e-15


@dataclass(frozen=True)
class Function:
    """One function of the features of an atom.

    Args:
        degree: Its degree l.
        order: Its order m, from -l to l.
        history: How it was coupled, "" for a harmonic.
        parity: 1 or -1.
        sum_of_degrees: Sum of the degrees of the harmonics it was coupled from.
    """

    degree: int
    order: int
    history: str
    parity: int
    sum_of_degrees: int


Functions = tuple[Function, ...]


def natural_parity(degree: int) -> int:
    """Parity of the spherical harmonics of a degree."""
    return 1 if degree % 2 == 0 else -1


def harmonics(max_degree: int) -> Functions:
    """Functions of the spherical harmonics up to a degree, m from -l to l.

    Examples:
        >>> functions = harmonics(1)
        >>> [(f.degree, f.order, f.parity) for f in functions]
        [(0, 0, 1), (1, -1, -1), (1, 0, -1), (1, 1, -1)]
    """
    return tuple(
        Function(degree, order, "", natural_parity(degree), degree)
        for degree in range(max_degree + 1)
        for order in range(-degree, degree + 1)
    )


def _sorted(functions: Iterable[Function]) -> Functions:
    """Functions sorted by (l, parity, history, m), as tensorpotential does."""
    return tuple(
        sorted(functions, key=lambda f: (f.degree, f.parity, f.history, f.order))
    )


def reduced(max_degree: int, parities: Iterable[Parity]) -> Functions:
    """Functions of a reduction: every (l, parity) kept, without history.

    Examples:
        >>> [(f.degree, f.parity) for f in reduced(1, [(0, 1), (1, 1), (1, -1)])][:3]
        [(0, 1), (1, -1), (1, -1)]
    """
    kept = set(parities)
    return _sorted(
        Function(degree, order, "", parity, degree)
        for parity in (-1, 1)
        for degree in range(max_degree + 1)
        if (degree, parity) in kept
        for order in range(-degree, degree + 1)
    )


def groups(
    functions: Functions, key: Callable[[Function], tuple[Hashable, ...]]
) -> dict[tuple, list[int]]:
    """Indices of the functions by key, keys sorted: groupby(...).indices of pandas.

    Examples:
        >>> groups(harmonics(1), lambda f: (f.degree,))
        {(0,): [0], (1,): [1, 2, 3]}
    """
    indices: dict[tuple, list[int]] = defaultdict(list)
    for index, function in enumerate(functions):
        indices[key(function)].append(index)

    return {k: indices[k] for k in sorted(indices)}


def _complex_to_real(degree: int) -> np.ndarray:
    """Matrix of tensorpotential from complex to real harmonics (c2r_harm_matrix)."""
    sqrt2 = math.sqrt(2.0)
    matrix = np.zeros((2 * degree + 1, 2 * degree + 1), dtype=complex)
    for m in range(-degree, 0):
        matrix[m + degree, degree + abs(m)] = 1 / sqrt2
        matrix[m + degree, degree - abs(m)] = -1.0j / sqrt2
    matrix[degree, degree] = 1
    for m in range(1, degree + 1):
        matrix[m + degree, degree + m] = (-1) ** m / sqrt2
        matrix[m + degree, degree - m] = 1.0j * (-1) ** m / sqrt2

    return (-1.0j) ** degree * matrix


@functools.lru_cache(maxsize=None)
def real_clebsch_gordan(l1: int, l2: int, degree: int) -> np.ndarray:
    """Clebsch-Gordan coefficients of real harmonics, as tensorpotential builds them.

    Returns:
        Coefficients by [M + L, m1 + l1, m2 + l2].

    Examples:
        >>> cg = real_clebsch_gordan(1, 1, 0)
        >>> np.round(cg[0], 4)
        array([[0.5774, 0.    , 0.    ],
               [0.    , 0.5774, 0.    ],
               [0.    , 0.    , 0.5774]])
    """
    coupled = np.einsum(
        "PM,Mij,ik,jl->Pkl",
        np.conjugate(_complex_to_real(degree).T),
        clebsch_gordan(l1, l2, degree),
        _complex_to_real(l1),
        _complex_to_real(l2),
    )
    real = np.real_if_close(coupled)
    if np.iscomplexobj(real):
        raise ValueError(f"complex coefficients for ({l1}, {l2}) to {degree}")

    return real


def lowest_parity_key(function: Function) -> tuple[int, str, int, int]:
    """Key of the groups of functions coupled together by a product."""
    return (function.degree, function.history, function.parity, function.sum_of_degrees)


@dataclass(frozen=True)
class Coupling:
    """Pairs of functions of two factors and their coefficients.

    The coupled function `output[p]` is the sum over the pairs p of
    `coefficients[p] * left[left_index[p]] * right[right_index[p]]`.

    Args:
        functions: Coupled functions.
        left_index: Function of the left factor of each pair.
        right_index: Function of the right factor of each pair.
        coefficients: Coefficient of each pair.
        output: Coupled function of each pair, in increasing order.
    """

    functions: Functions
    left_index: np.ndarray
    right_index: np.ndarray
    coefficients: np.ndarray
    output: np.ndarray

    def matrix(self) -> np.ndarray:
        """Coefficient of each pair in each coupled function.

        Returns:
            A matrix of shape (pairs, functions).
        """
        matrix = np.zeros((len(self.output), len(self.functions)))
        matrix[np.arange(len(self.output)), self.output] = self.coefficients
        return matrix


# pylint: disable-next=too-many-arguments,too-many-locals
def couple(
    left: Functions,
    right: Functions,
    *,
    max_degree: int,
    output_degree: int,
    parities: Iterable[Parity],
    dropped: Iterable[tuple[str, int]],
    factors: Mapping[tuple[int, int, int], float],
    symmetric: bool = False,
    parity_in_history: bool = False,
) -> Coupling:
    """Couple the functions of two factors (real_coupling_metainformation).

    Args:
        left: Functions of the left factor.
        right: Functions of the right factor.
        max_degree: Largest l of the functions of the factors which are used.
        output_degree: Largest l of the coupled functions.
        parities: (l, parity) of the coupled functions which are kept.
        dropped: (history, l) of the coupled functions which are left out.
        factors: Factor of the coefficients of (l1, l2) coupled to l, 1 if
            the triple is not given.
        symmetric: Whether both factors are the same features: a pair of
            groups is coupled once, and the pairs of functions which only
            differ by their order are merged.
        parity_in_history: Whether the history marks the parity of each
            function, "(1-,2+)", as the message of the second layer does.

    Examples:
        The product of two sets of harmonics of l = 1 has functions of l = 0
        and l = 2 only, of even parity:

        >>> one = tuple(f for f in harmonics(1) if f.degree == 1)
        >>> coupling = couple(one, one, max_degree=1, output_degree=2,
        ...     parities=[(0, 1), (1, -1), (2, 1)], dropped=[], factors={},
        ...     symmetric=True)
        >>> sorted({(f.degree, f.history) for f in coupling.functions})
        [(0, '(1,1)'), (2, '(1,1)')]
    """
    kept = set(parities)
    left_groups = groups(left, lowest_parity_key)
    right_groups = groups(right, lowest_parity_key)
    left_at = {(f.degree, f.order, f.history, f.parity): i for i, f in enumerate(left)}
    right_at = {
        (f.degree, f.order, f.history, f.parity): i for i, f in enumerate(right)
    }

    rows = []
    visited: set[str] = set()
    for l1, history1, p1, sum1 in left_groups:
        for l2, history2, p2, sum2 in right_groups:
            if l1 > max_degree or l2 > max_degree:
                continue
            if symmetric and l2 > l1:
                continue

            if parity_in_history:
                sign1, sign2 = ("+" if p1 > 0 else "-"), ("+" if p2 > 0 else "-")
                history = f"({history1}{l1}{sign1},{history2}{l2}{sign2})"
                swapped = f"({history2}{l2}{sign2},{history1}{l1}{sign1})"
            else:
                history = f"({history1}{l1},{history2}{l2})"
                swapped = f"({history2}{l2},{history1}{l1})"
            if symmetric:
                if history in visited or swapped in visited:
                    continue
                visited.update((history, swapped))

            parity = p1 * p2
            for degree in range(abs(l1 - l2), l1 + l2 + 1):
                if degree > output_degree or (degree, parity) not in kept:
                    continue
                coefficients = real_clebsch_gordan(l1, l2, degree) * factors.get(
                    (l1, l2, degree), 1.0
                )
                for order in range(-degree, degree + 1):
                    pairs = _pairs(
                        coefficients[order + degree],
                        [left_at[l1, m, history1, p1] for m in range(-l1, l1 + 1)],
                        [right_at[l2, m, history2, p2] for m in range(-l2, l2 + 1)],
                        merge=symmetric,
                    )
                    if pairs:
                        function = Function(degree, order, history, parity, sum1 + sum2)
                        rows.append((function, pairs))

    removed = set(dropped)
    rows = [row for row in rows if (row[0].history, row[0].degree) not in removed]
    rows.sort(
        key=lambda row: (row[0].degree, row[0].parity, row[0].history, row[0].order)
    )

    output = [i for i, (_, pairs) in enumerate(rows) for _ in pairs]
    return Coupling(
        functions=tuple(function for function, _ in rows),
        left_index=np.array([a for _, pairs in rows for a, _, _ in pairs], dtype=int),
        right_index=np.array([b for _, pairs in rows for _, b, _ in pairs], dtype=int),
        coefficients=np.array([c for _, pairs in rows for _, _, c in pairs]),
        output=np.array(output, dtype=int),
    )


def _pairs(
    coefficients: np.ndarray,
    left: Sequence[int],
    right: Sequence[int],
    merge: bool,
) -> list[tuple[int, int, float]]:
    """Pairs of functions with a coefficient for one coupled function.

    Args:
        coefficients: Coefficients by [m1 + l1, m2 + l2].
        left: Index of the left function of each order m1, from -l1.
        right: Index of the right function of each order m2, from -l2.
        merge: Whether the pairs (a, b) and (b, a) are one, the coefficients
            added, for the product of features with themselves.
    """
    pairs = []
    for i, j in np.argwhere(coefficients != 0):
        coefficient = float(coefficients[i, j])
        if abs(coefficient) > ZERO:
            pairs.append((left[i], right[j], coefficient))
    if not merge:
        return pairs

    merged: dict[tuple[int, int], float] = defaultdict(float)
    for a, b, coefficient in pairs:
        merged[max(a, b), min(a, b)] += coefficient
    return [(a, b, c) for (a, b), c in merged.items() if abs(c) > ZERO]


@dataclass(frozen=True)
class Collection:
    """How a linear layer mixes the channels of the functions of two features.

    FCRight2Left of tensorpotential: each group of functions of the left
    features, of the same (l, parity, history), has its own weights; the
    groups of the right features of the same (l, parity) are added to it,
    each with its own weights.

    Args:
        left_group: Group of the weights of each function of the left features.
        right_index: Function of the right features of each added term.
        right_group: Group of the weights of each added term.
        target: Function of the result of each added term.
        norm: Factor of each function of the result.
    """

    left_group: np.ndarray
    right_index: np.ndarray
    right_group: np.ndarray
    target: np.ndarray
    norm: np.ndarray

    @property
    def num_left_groups(self) -> int:
        """Number of groups of weights of the left features."""
        return int(self.left_group.max()) + 1

    @property
    def num_right_groups(self) -> int:
        """Number of groups of weights of the added terms."""
        return int(self.right_group.max()) + 1

    def target_matrix(self) -> np.ndarray:
        """One where an added term goes to a function, shape (terms, functions)."""
        matrix = np.zeros((len(self.target), len(self.left_group)))
        matrix[np.arange(len(self.target)), self.target] = 1.0
        return matrix


def collection(left: Functions, right: Functions) -> Collection:
    """Tables of a linear layer mixing two features, the left ones kept.

    Examples:
        >>> tables = collection(harmonics(1), harmonics(1))
        >>> tables.left_group.tolist(), tables.target.tolist()
        ([0, 1, 1, 1], [0, 1, 2, 3])
    """

    def key(function: Function) -> tuple[int, int, str]:
        return (function.degree, function.parity, function.history)

    left_groups = groups(left, key)
    right_groups = groups(right, key)

    left_group = np.zeros(len(left), dtype=int)
    for group, indices in enumerate(left_groups.values()):
        left_group[indices] = group

    target, right_index, right_group = [], [], []
    counts = np.ones(len(left_groups))
    count = 0
    for group, ((degree, parity, _), indices) in enumerate(left_groups.items()):
        for (other_degree, other_parity, _), other in right_groups.items():
            if other_degree == degree and other_parity == parity:
                target += indices
                right_index += other
                right_group += [count] * len(other)
                count += 1
                counts[group] += 1

    return Collection(
        left_group=left_group,
        right_index=np.array(right_index, dtype=int),
        right_group=np.array(right_group, dtype=int),
        target=np.array(target, dtype=int),
        norm=1.0 / np.sqrt(counts[left_group]),
    )


@dataclass(frozen=True)
class Reduction:
    """Functions an input of a reduction contributes, and where.

    Args:
        index: Function of the input of each term.
        group: Group of the weights of each term, its (parity, l, history).
        target: Function of the result of each term, of the same (l, m, parity).
    """

    index: np.ndarray
    group: np.ndarray
    target: np.ndarray

    @property
    def num_groups(self) -> int:
        """Number of groups of weights."""
        return int(self.group.max()) + 1

    def blocks(self) -> tuple[np.ndarray, np.ndarray]:
        """Terms of each group padded to the size of the largest one.

        Returns:
            The term of each place of each group, len(index) where there is
            none, shape (groups, size), and the place of each term in the
            flattened groups.
        """
        size = int(np.bincount(self.group).max())
        blocks = np.full((self.num_groups, size), len(self.index), dtype=int)
        places = np.zeros(len(self.index), dtype=int)
        filled = np.zeros(self.num_groups, dtype=int)
        for term, group in enumerate(self.group):
            blocks[group, filled[group]] = term
            places[term] = group * size + filled[group]
            filled[group] += 1
        return blocks, places

    def target_matrix(self, num_functions: int) -> np.ndarray:
        """One where a term goes to a function, shape (terms, functions)."""
        matrix = np.zeros((len(self.target), num_functions))
        matrix[np.arange(len(self.target)), self.target] = 1.0
        return matrix


def reduction(
    functions: Functions,
    result: Functions,
    max_degree: int,
    parities: Iterable[Parity],
) -> Reduction:
    """Tables of one input of a reduction (FunctionReduceN.collector).

    Args:
        functions: Functions of the input.
        result: Functions of the result, see reduced.
        max_degree: Largest l of the functions of the input which are taken.
        parities: (l, parity) of the functions which are taken.

    Examples:
        >>> tables = reduction(harmonics(1), reduced(1, [(0, 1)]), 1, [(0, 1)])
        >>> tables.index.tolist(), tables.target.tolist()
        ([0], [0])
    """
    kept = set(parities)

    def key(function: Function) -> tuple[int, int, str]:
        return (function.parity, function.degree, function.history)

    index = [
        i
        for (parity, degree, _), indices in groups(functions, key).items()
        if degree <= max_degree and (degree, parity) in kept
        for i in indices
    ]
    taken = tuple(functions[i] for i in index)

    group = np.zeros(len(taken), dtype=int)
    for number, indices in enumerate(groups(taken, key).values()):
        group[indices] = number

    position = {(f.degree, f.order, f.parity): i for i, f in enumerate(result)}
    return Reduction(
        index=np.array(index, dtype=int),
        group=group,
        target=np.array(
            [position[f.degree, f.order, f.parity] for f in taken], dtype=int
        ),
    )


@dataclass(frozen=True)
class ReductionTables:
    """Tables of a reduction: its functions and the ones of each input.

    Args:
        functions: Functions of the result.
        inputs: Tables of each input, in order.
    """

    functions: Functions
    inputs: tuple[Reduction, ...]


def reduction_tables(
    inputs: Iterable[Functions],
    degrees: Iterable[int],
    parities: Iterable[Parity],
) -> ReductionTables:
    """Tables of a reduction of several inputs, see reduction."""
    degrees, parities = tuple(degrees), tuple(parities)
    functions = reduced(max(degrees), parities)

    return ReductionTables(
        functions=functions,
        inputs=tuple(
            reduction(features, functions, degree, parities)
            for features, degree in zip(inputs, degrees)
        ),
    )


# the fields are named after the instructions of tensorpotential
# pylint: disable=invalid-name,too-many-instance-attributes
@dataclass(frozen=True)
class Tables:
    """Couplings of the two layers of GRACE-2L, named as their instructions.

    AA2 and BB2 have the tables of AA1 and BB1, and B0 the harmonics of A.
    """

    A1: Collection
    AA: Coupling
    AA1: Collection
    AAA: Coupling
    AAAA: Coupling
    I1: ReductionTables
    I: ReductionTables
    rho: ReductionTables
    YI: Coupling
    B: ReductionTables
    B1: Collection
    BB: Coupling
    BB1: Collection
    BBB: Coupling
    BBBB: Coupling
    I2: ReductionTables


# pylint: enable=invalid-name,too-many-instance-attributes


def _product(
    config: ProductConfig,
    left: Functions,
    right: Functions,
    factors: Mapping[tuple[int, int, int], float],
    *,
    symmetric: bool = False,
    parity_in_history: bool = False,
) -> Coupling:
    return couple(
        left,
        right,
        max_degree=config.max_degree,
        output_degree=config.output_degree,
        parities=config.parities,
        dropped=config.dropped,
        factors=factors,
        symmetric=symmetric,
        parity_in_history=parity_in_history,
    )


# pylint: disable-next=too-many-locals
def layer_tables(network: NetworkConfig) -> Tables:
    """Couplings of GRACE-2L for a configuration, see NetworkConfig.tables."""
    factors = network.coupling_factors()
    first, second = network.first, network.second

    a = harmonics(network.max_degree)
    aa = _product(first.aa, a, a, factors, symmetric=True)
    aaa = _product(first.aaa, aa.functions, a, factors)
    aaaa = _product(first.aaaa, aa.functions, aa.functions, factors, symmetric=True)
    first_products = (a, aa.functions, aaa.functions, aaaa.functions)
    i1 = reduction_tables(first_products, first.i1.degrees, first.i1.parities)
    i = reduction_tables((i1.functions,), first.i.degrees, first.i.parities)
    rho = reduction_tables(first_products, first.rho.degrees, first.rho.parities)

    yi = _product(second.yi, a, i.functions, factors, parity_in_history=True)
    b = reduction_tables((yi.functions, a), second.b.degrees, second.b.parities)
    bb = _product(second.bb, b.functions, b.functions, factors, symmetric=True)
    bbb = _product(second.bbb, bb.functions, b.functions, factors)
    bbbb = _product(second.bbbb, bb.functions, bb.functions, factors, symmetric=True)
    second_products = (b.functions, bb.functions, bbb.functions, bbbb.functions)
    i2 = reduction_tables(second_products, second.i2.degrees, second.i2.parities)

    return Tables(
        A1=collection(a, a),
        AA=aa,
        AA1=collection(aa.functions, a),
        AAA=aaa,
        AAAA=aaaa,
        I1=i1,
        I=i,
        rho=rho,
        YI=yi,
        B=b,
        B1=collection(b.functions, b.functions),
        BB=bb,
        BB1=collection(bb.functions, b.functions),
        BBB=bbb,
        BBBB=bbbb,
        I2=i2,
    )
