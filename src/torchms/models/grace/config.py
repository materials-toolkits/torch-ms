"""Configuration of GRACE: the fields of config.yaml, in this directory."""

from __future__ import annotations

import functools
from dataclasses import dataclass

from torchms.data.constants import symbol_to_number
from torchms.models.estimator.config import YamlConfig
from torchms.models.grace.couplings import Tables, layer_tables

# (l, parity) of a function: parity 1 or -1
Parity = tuple[int, int]


@dataclass(frozen=True)
class GraphConfig:
    """Graph of the model.

    Args:
        radius: Atoms closer than this radius are connected, in Å.
    """

    radius: float


@dataclass(frozen=True)
class ProductConfig:
    """Product of two equivariant features, coupled with Clebsch-Gordan coefficients.

    Args:
        max_degree: Largest l of the functions of the factors which are used.
        output_degree: Largest l of the coupled functions.
        parities: (l, parity) of the coupled functions which are kept.
        dropped: Couplings left out, as [history, l]: the history says which
            functions were coupled to which degrees, "((1,0)1,2)".
    """

    max_degree: int
    output_degree: int
    parities: tuple[Parity, ...]
    dropped: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class ReductionConfig:
    """Linear reduction of several features to fewer channels.

    Args:
        channels: Channels of the result.
        degrees: Largest l of the functions taken from each input.
        parities: (l, parity) of the functions of the result.
        per_element: Whether the weights depend on the element of the atom.
    """

    channels: int
    degrees: tuple[int, ...]
    parities: tuple[Parity, ...]
    per_element: bool


@dataclass(frozen=True)
class FirstLayerConfig:  # pylint: disable=too-many-instance-attributes
    """First layer: products of sums over the neighbours of each atom.

    Args:
        channels: Radial functions of the layer, and channels of the features
            whose products are taken.
        aa: Product of two sums.
        aaa: Product of three sums.
        aaaa: Product of four sums.
        i1: Reduction of the sums and of their products.
        i: Reduction of i1, the features sent to the second layer.
        rho: Invariants of the layer.
    """

    channels: int
    aa: ProductConfig
    aaa: ProductConfig
    aaaa: ProductConfig
    i1: ReductionConfig
    i: ReductionConfig
    rho: ReductionConfig


@dataclass(frozen=True)
class SecondLayerConfig:  # pylint: disable=too-many-instance-attributes
    """Second layer: products of sums over the neighbours of their features.

    Args:
        channels: Radial functions of the layer.
        yi: Sum over the neighbours of their features times the harmonics.
        b: Reduction of the sums, whose channels are the ones of the products.
        bb: Product of two sums.
        bbb: Product of three sums.
        bbbb: Product of four sums.
        i2: Invariants of the layer.
    """

    channels: int
    yi: ProductConfig
    b: ReductionConfig
    bb: ProductConfig
    bbb: ProductConfig
    bbbb: ProductConfig
    i2: ReductionConfig


@dataclass(frozen=True)
class NetworkConfig:  # pylint: disable=too-many-instance-attributes
    """Hyperparameters of the network.

    Args:
        elements: Symbols of the elements, in the order of the embeddings.
        embedding_size: Size of the chemical embedding of an element.
        radial_basis: Chebyshev polynomials of the distance.
        cutoff_power: Power of the smooth cutoff of the distance.
        radial_hidden: Hidden layers of the radial functions.
        max_degree: Largest degree l of the spherical harmonics.
        avg_num_neighbors: Mean number of neighbours in the training set,
            which divides the sums over the neighbours.
        length_epsilon: Added to the square of a length before its root.
        norm_epsilon: Added to the mean square of the RMS norms.
        readout_hidden: Hidden layer of the read-out.
        normalization: Factors of the Clebsch-Gordan coefficients of the
            products, [l1, l2, l, factor], l1 >= l2.
        first: First layer.
        second: Second layer.
    """

    elements: tuple[str, ...]
    embedding_size: int
    radial_basis: int
    cutoff_power: int
    radial_hidden: tuple[int, ...]
    max_degree: int
    avg_num_neighbors: float
    length_epsilon: float
    norm_epsilon: float
    readout_hidden: int
    normalization: tuple[tuple[int, int, int, float], ...]
    first: FirstLayerConfig
    second: SecondLayerConfig

    def atomic_numbers(self) -> tuple[int, ...]:
        """Atomic number of each element of the model, in its order.

        Examples:
            >>> Config.load().model.atomic_numbers()[:3]  # Ac, Ag, Al
            (89, 47, 13)
        """
        return tuple(symbol_to_number(symbol) for symbol in self.elements)

    def coupling_factors(self) -> dict[tuple[int, int, int], float]:
        """Factor of the coefficients of (l1, l2) coupled to l, by (l1, l2, l).

        Both orders of l1 and l2 are given. The couplings which are not in the
        table have a factor of 1.

        Examples:
            >>> factors = Config.load().model.coupling_factors()
            >>> factors[1, 1, 0], factors[3, 4, 1] == factors[4, 3, 1]
            (0.5773502691896258, True)
        """
        factors = {}
        for l1, l2, degree, factor in self.normalization:
            factors[l1, l2, degree] = factor
            factors[l2, l1, degree] = factor
        return factors

    def tables(self) -> Tables:
        """Which functions each layer couples, and with which coefficients.

        Computed once for a configuration.

        Examples:
            >>> tables = Config.load().model.tables()
            >>> len(tables.AA.functions), len(tables.AAA.functions)  # functions
            (141, 637)
            >>> len(tables.AAA.output)  # pairs of functions coupled
            3161
        """
        return _tables(self)


@functools.lru_cache(maxsize=None)
def _tables(network: NetworkConfig) -> Tables:
    return layer_tables(network)


@dataclass(frozen=True)
class MembersConfig:
    """Files of the archive of the weights.

    Args:
        index: Index of the checkpoint of TensorFlow.
        data: Values of the variables of the checkpoint.
        instructions: model.yaml, the instructions of tensorpotential and
            their arguments.
    """

    index: str
    data: str
    instructions: str


@dataclass(frozen=True)
class UpstreamConfig:
    """How the weights of tensorpotential are read and checked.

    Args:
        members: Files of the archive.
        variable_prefix: Start of the name of the variables of the model in
            the checkpoint, before the name of the parameter here.
        variable_suffix: End of the name of the variables of the checkpoint.
        instructions: Instructions of model.yaml by name, with the arguments
            the rewrite is written for.
    """

    members: MembersConfig
    variable_prefix: str
    variable_suffix: str
    instructions: dict[str, dict[str, object]]

    def parameter_name(self, variable: str) -> str | None:
        """Name of the parameter of the rewrite of a variable of the checkpoint.

        Returns:
            The name, or None for a variable which is not one of the model.

        Examples:
            >>> upstream = Config.load().upstream
            >>> upstream.parameter_name(
            ...     "model/instructions/R/layers/0/w/.ATTRIBUTES/VARIABLE_VALUE"
            ... )
            'R.layers.0.w'
            >>> upstream.parameter_name("step/.ATTRIBUTES/VARIABLE_VALUE") is None
            True
        """
        prefix, suffix = self.variable_prefix, self.variable_suffix
        if not variable.startswith(prefix) or not variable.endswith(suffix):
            return None

        return variable[len(prefix) : -len(suffix)].replace("/", ".")


@dataclass(frozen=True, kw_only=True)
class Config(YamlConfig):
    """Configuration of GRACE-2L-OAM-L, the one of config.yaml by default.

    Args:
        graph: Radius of the graph.
        model: Hyperparameters of the network.
        upstream: How the weights of tensorpotential are read and checked.
    """

    graph: GraphConfig
    model: NetworkConfig
    upstream: UpstreamConfig
