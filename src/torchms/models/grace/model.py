# Derived from tensorpotential (https://github.com/ICAMS/grace-tensorpotential),
# commit 52e61453bc59d5eb824994458b3f4afca998084b (version 0.6.2.2), Copyright
# (c) ICAMS, Ruhr University Bochum / ACEworks GmbH, Academic Software Licence:
# academic, non-commercial use only (see LICENSE in this directory). This file
# and the others of this directory are distributed under the same licence.
#
# Changes (2026-11-30): this file is a rewrite with torch of the energy
# prediction of the GRACE-2L foundation models, for inference only. TensorFlow,
# the instructions of tensorpotential, forces, stress, virials, the
# uncertainty of the predictions, LoRA, training, the dense layout of the
# neighbours and the conversion from ASE are removed. The checkpoint of
# TensorFlow is read without TensorFlow, graphs are built by torchms.graph,
# and batches are torchms Structures.
"""Energy prediction of the pretrained GRACE-2L-OAM-L model.

GRACE, the graph atomic cluster expansion, needs the pairs of atoms closer
than 6 Å: there are no triplets in its graph. In each of its two layers, an
atom sums over its neighbours a radial function times the spherical
harmonics of the direction (l up to 4) times a feature of the neighbour: its
element in the first layer, the equivariant features of the first layer in
the second one. These sums are multiplied together, up to four of them,
coupled with Clebsch-Gordan coefficients: the products depend on up to five
atoms in the first layer. Linear reductions of the sums and of their products
give the features passed to the second layer and the invariants of each
layer, from which a small network gives the energy of each atom.

The modules are named after the instructions of tensorpotential (A, AA, I1,
...), whose names are the ones of the variables of the checkpoint.

Weights are the ones published by ICAMS, see config.yaml: a checkpoint of
TensorFlow read by torchms.models.estimator.tensor_bundle.
"""

from __future__ import annotations

import math
import os
import tarfile
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from jaxtyping import Float, Int
from torch import nn

from torchms.data.augmentation.transforms import Compose, Transform
from torchms.data.batching import Structures
from torchms.graph.geometry import cartesian
from torchms.graph.graph import Graph
from torchms.graph.transforms import AddRadiusGraph, attached_graph
from torchms.models.estimator.pretrained import (
    InvalidWeights,
    PretrainedModel,
    different_arguments,
    element_index,
    element_table,
)
from torchms.models.estimator.tensor_bundle import InvalidBundle, read_bundle
from torchms.models.estimator.weights import download
from torchms.models.grace.config import Config, ReductionConfig
from torchms.models.grace.couplings import Collection, Coupling, ReductionTables
from torchms.models.layers.basis import polynomial_cutoff, real_spherical_harmonics


def chebyshev_basis(
    distance: Float[torch.Tensor, "n"], radius: float, num_functions: int, p: int
) -> Float[torch.Tensor, "n num_functions"]:
    """Chebyshev polynomials of the distance times a smooth cutoff (RadialBasis).

    The polynomials T_1 to T_n of the first kind of 1 - 2 |1 - r / radius|,
    times polynomial_cutoff: the basis "Cheb" of tensorpotential. They are
    zero beyond the radius.

    Examples:
        >>> basis = chebyshev_basis(torch.tensor([0.0, 3.0, 6.0]), 6.0, 3, p=5)
        >>> basis
        tensor([[-1.0000,  1.0000, -1.0000],
                [ 0.0000, -0.7734, -0.0000],
                [ 0.0000,  0.0000,  0.0000]])
    """
    x = 2.0 * (1.0 - torch.abs(1.0 - distance / radius)) - 1.0

    polynomials = [torch.ones_like(x), x]
    for _ in range(2, num_functions + 1):
        polynomials.append(2.0 * x * polynomials[-1] - polynomials[-2])
    basis = torch.stack(polynomials[1 : num_functions + 1], dim=-1)

    return basis * polynomial_cutoff(distance, radius, p).unsqueeze(-1)


def weight(*shape: int) -> nn.Parameter:
    """Parameter drawn from a normal distribution, as tensorpotential does."""
    return nn.Parameter(torch.randn(*shape, dtype=torch.float64))


def constant(values: np.ndarray) -> torch.Tensor:
    """Table of a layer as a tensor: integers as int64, numbers in double precision."""
    if np.issubdtype(values.dtype, np.integer):
        return torch.from_numpy(values.astype(np.int64))
    return torch.from_numpy(values.astype(np.float64))


class Linear(nn.Module):
    """Linear layer without bias, normalized by the square root of its input."""

    def __init__(self, num_in: int, num_out: int):
        super().__init__()
        self.w = weight(num_in, num_out)

    def forward(self, x: Float[torch.Tensor, "... i"]) -> Float[torch.Tensor, "... o"]:
        """x times the weights, divided by the square root of the size of x."""
        return x @ self.w / math.sqrt(self.w.shape[0])


class RadialFunctions(nn.Module):
    """Radial functions of the edges, one per channel and degree (R, R1).

    A network of the radial basis, repeated over the orders m of each degree.
    """

    degree: torch.Tensor

    def __init__(
        self, num_basis: int, hidden: Sequence[int], channels: int, max_degree: int
    ):
        super().__init__()
        sizes = [num_basis, *hidden, channels * (max_degree + 1)]
        self.layers = nn.ModuleList(
            Linear(num_in, num_out) for num_in, num_out in zip(sizes, sizes[1:])
        )
        self.channels = channels
        self.register_buffer(
            "degree",
            torch.tensor(
                [
                    degree
                    for degree in range(max_degree + 1)
                    for _ in range(2 * degree + 1)
                ]
            ),
            persistent=False,
        )

    def forward(
        self, basis: Float[torch.Tensor, "n_edges b"]
    ) -> Float[torch.Tensor, "n_edges channels harmonics"]:
        """Radial function of each channel, for each harmonic of its degree."""
        x = basis
        for layer in self.layers[:-1]:
            x = F.silu(layer(x))
        x = self.layers[-1](x)

        return x.view(len(x), self.channels, -1)[..., self.degree]


class ChemicalEmbedding(nn.Module):
    """Embedding of each element (Z)."""

    def __init__(self, num_elements: int, size: int):
        super().__init__()
        self.w = weight(num_elements, size)

    def forward(
        self, element: Int[torch.Tensor, "n_atoms"]
    ) -> Float[torch.Tensor, "n_atoms size"]:
        """Embedding of the element of each atom."""
        return self.w[element]


class SingleParticleBasis(nn.Module):
    """Sum over the neighbours of an atom of R Y times their element (A, B0)."""

    def __init__(self, embedding_size: int, channels: int, avg_num_neighbors: float):
        super().__init__()
        self.lin_transform = Linear(embedding_size, channels)
        self.avg_num_neighbors = avg_num_neighbors

    def forward(
        self,
        graph: Graph,
        edges: Float[torch.Tensor, "n_edges channels harmonics"],
        neighbours: Float[torch.Tensor, "n_atoms embedding"],
    ) -> Float[torch.Tensor, "n_atoms channels harmonics"]:
        """
        Args:
            graph: Graph of the structures, the receiver of an edge its centre.
            edges: Radial functions times the harmonics of each edge.
            neighbours: Chemical embedding of each atom.
        """
        element = graph.unpool_senders(self.lin_transform(neighbours))

        return (
            graph.aggregate_edges_to_nodes(edges * element.unsqueeze(-1))
            / self.avg_num_neighbors
        )


class Collector(nn.Module):
    """Linear mixing of the channels of two features (A1, AA1, AA2, B1, BB1, BB2).

    FCRight2Left of tensorpotential: the channels of each group of the left
    features, of the same (l, parity, history), are mixed with their own
    weights, and the ones of the groups of the right features of the same
    (l, parity) are added.
    """

    left_group: torch.Tensor
    right_index: torch.Tensor
    right_group: torch.Tensor
    target: torch.Tensor
    norm: torch.Tensor

    def __init__(
        self, tables: Collection, channels: int, left_channels: int, right_channels: int
    ):
        super().__init__()
        self.w_left = weight(channels, left_channels, tables.num_left_groups)
        self.w_right = weight(channels, right_channels, tables.num_right_groups)
        for name, values in (
            ("left_group", tables.left_group),
            ("right_index", tables.right_index),
            ("right_group", tables.right_group),
            ("target", tables.target_matrix()),
            ("norm", tables.norm),
        ):
            self.register_buffer(name, constant(values), persistent=False)

    def forward(
        self,
        left: Float[torch.Tensor, "n_atoms c_left f"],
        right: Float[torch.Tensor, "n_atoms c_right g"],
    ) -> Float[torch.Tensor, "n_atoms channels f"]:
        """Mixed channels of the left features, plus the ones of the right features."""
        mixed = torch.einsum("knf,anf->akf", self.w_left[..., self.left_group], left)
        added = torch.einsum(
            "knt,ant->akt",
            self.w_right[..., self.right_group],
            right[..., self.right_index],
        )
        mixed = mixed / math.sqrt(left.shape[1])
        added = added / math.sqrt(right.shape[1])

        return (mixed + added @ self.target) * self.norm


class Product(nn.Module):
    """Product of two features, coupled (AA, AAA, AAAA, BB, BBB, BBBB).

    Each coupled function is a sum of products of a function of each factor,
    with Clebsch-Gordan coefficients.
    """

    left_index: torch.Tensor
    right_index: torch.Tensor
    coefficients: torch.Tensor

    def __init__(self, coupling: Coupling):
        super().__init__()
        self.register_buffer(
            "left_index", constant(coupling.left_index), persistent=False
        )
        self.register_buffer(
            "right_index", constant(coupling.right_index), persistent=False
        )
        # coefficient of each pair of functions in each coupled function
        self.register_buffer(
            "coefficients", constant(coupling.matrix()), persistent=False
        )

    def forward(
        self,
        left: Float[torch.Tensor, "... f"],
        right: Float[torch.Tensor, "... g"],
    ) -> Float[torch.Tensor, "... h"]:
        """Coupled functions of the product of the factors, channel by channel."""
        pairs = left[..., self.left_index] * right[..., self.right_index]
        return pairs @ self.coefficients


class Message(nn.Module):
    """Sum over the neighbours of R Y times their features, coupled (YI).

    The products of every harmonic and every function of the features are
    summed over the neighbours, then coupled, as tensorpotential does: the
    sum has fewer values than the pairs which are coupled.
    """

    pair_index: torch.Tensor
    coefficients: torch.Tensor

    def __init__(self, coupling: Coupling, num_features: int, avg_num_neighbors: float):
        """
        Args:
            coupling: Coupling of the harmonics (left) and the features (right).
            num_features: Number of functions of the features.
            avg_num_neighbors: Mean number of neighbours, dividing the sum.
        """
        super().__init__()
        self.avg_num_neighbors = avg_num_neighbors
        # each pair of a harmonic and a function in their outer product
        pair_index = coupling.left_index * num_features + coupling.right_index
        self.register_buffer("pair_index", constant(pair_index), persistent=False)
        self.register_buffer(
            "coefficients", constant(coupling.matrix()), persistent=False
        )

    def forward(
        self,
        graph: Graph,
        edges: Float[torch.Tensor, "n_edges channels harmonics"],
        features: Float[torch.Tensor, "n_atoms channels f"],
    ) -> Float[torch.Tensor, "n_atoms channels g"]:
        """
        Args:
            graph: Graph of the structures, the receiver of an edge its centre.
            edges: Radial functions times the harmonics of each edge.
            features: Equivariant features of each atom.
        """
        neighbours = graph.unpool_senders(features)
        outer = (edges.unsqueeze(-1) * neighbours.unsqueeze(-2)).flatten(2)
        summed = graph.aggregate_edges_to_nodes(outer) / self.avg_num_neighbors

        return summed[..., self.pair_index] @ self.coefficients


class ReductionInput(nn.Module):  # pylint: disable=abstract-method
    """Tables of one input of a reduction, see couplings.Reduction."""

    index: torch.Tensor
    group: torch.Tensor
    blocks: torch.Tensor
    places: torch.Tensor
    target: torch.Tensor

    def __init__(self, tables: ReductionTables, number: int):
        super().__init__()
        reduction = tables.inputs[number]
        blocks, places = reduction.blocks()
        for name, values in (
            ("index", reduction.index),
            ("group", reduction.group),
            ("blocks", blocks),
            ("places", places),
            ("target", reduction.target_matrix(len(tables.functions))),
        ):
            self.register_buffer(name, constant(values), persistent=False)


class Reduction(nn.Module):
    """Linear reduction of several features to fewer channels (I1, I, rho, B, I2).

    FunctionReduceN of tensorpotential: the functions of each input of the
    same (parity, l, history) share weights, which can depend on the element
    of the atom, and are added to the function of the result of the same
    (l, m, parity).
    """

    def __init__(
        self,
        tables: ReductionTables,
        config: ReductionConfig,
        inputs: Sequence[tuple[str, int]],
        num_elements: int,
    ):
        """
        Args:
            tables: Tables of the reduction.
            config: Its configuration.
            inputs: Name of each input, in the names of the weights, and its
                number of channels.
            num_elements: Number of elements, for weights per element.
        """
        super().__init__()
        self.names = tuple(name for name, _ in inputs)
        self.per_element = config.per_element
        self.terms = nn.ModuleList(
            ReductionInput(tables, number) for number in range(len(inputs))
        )
        for (name, channels), terms in zip(inputs, tables.inputs):
            shape = (config.channels, channels, terms.num_groups)
            if config.per_element:
                shape = (num_elements, *shape)
            self.register_parameter(f"reducing_{name}", weight(*shape))

    def forward(
        self,
        features: Sequence[Float[torch.Tensor, "n_atoms channels f"]],
        element: Int[torch.Tensor, "n_atoms"],
    ) -> Float[torch.Tensor, "n_atoms out g"]:
        """Sum of the reduced inputs.

        Args:
            features: Each input, in the order of the names of the weights.
            element: Index of the element of each atom.
        """
        total = None
        for name, terms, x in zip(self.names, self.terms, features):
            assert isinstance(terms, ReductionInput)
            w = getattr(self, f"reducing_{name}")
            taken = x[..., terms.index]
            if self.per_element:
                # functions grouped by their weights, padded with a zero, so
                # that the weights of the element of each atom are not repeated
                # over the functions
                grouped = F.pad(taken, (0, 1))[..., terms.blocks]
                reduced = torch.einsum("akng,angm->akgm", w[element], grouped)
                reduced = reduced.flatten(2)[..., terms.places]
            else:
                reduced = torch.einsum("knf,anf->akf", w[..., terms.group], taken)
            reduced = reduced @ terms.target / math.sqrt(x.shape[1])
            total = reduced if total is None else total + reduced

        assert total is not None
        return total


class RMSNorm(nn.Module):
    """Normalization of invariant features by their root mean square (I_nl_LN, I_0_LN).

    Either of all the channels, or of all but the first one, which is kept
    as it is: the linear term of the read-out.
    """

    def __init__(self, channels: int, epsilon: float, keep_first: bool):
        super().__init__()
        self.keep_first = keep_first
        self.epsilon = epsilon
        self.scale = weight(1, channels - int(keep_first), 1)

    def forward(
        self, x: Float[torch.Tensor, "n_atoms channels 1"]
    ) -> Float[torch.Tensor, "n_atoms channels 1"]:
        """Features divided by their root mean square, times a scale per channel."""
        first, normalized = (x[:, :1], x[:, 1:]) if self.keep_first else (None, x)
        rms = torch.rsqrt(normalized.square().mean(dim=1, keepdim=True) + self.epsilon)
        normalized = normalized * rms * self.scale

        return normalized if first is None else torch.cat([first, normalized], dim=1)


class Readout(nn.Module):
    """Energy of each atom from the invariants of both layers (LinMLPOut2ScalarTarget).

    The first channel of the invariants is added as it is, the other ones go
    through a network with a hidden layer.
    """

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.mlp = nn.ModuleDict(
            {"layer0": Linear(channels - 1, hidden), "layer1": Linear(hidden, 1)}
        )

    def forward(
        self,
        first: Float[torch.Tensor, "n_atoms channels 1"],
        second: Float[torch.Tensor, "n_atoms channels 1"],
    ) -> Float[torch.Tensor, "n_atoms"]:
        """Energy of each atom from the invariants of the two layers."""
        invariants = first[..., 0] + second[..., 0]
        hidden = torch.tanh(self.mlp["layer0"](invariants[:, 1:]))

        return self.mlp["layer1"](hidden)[:, 0] + invariants[:, 0]


class Shift(nn.Module):
    """Energy of an atom of each element (TrainableShiftTarget)."""

    def __init__(self, num_elements: int):
        super().__init__()
        self.at_shifts = weight(num_elements, 1)

    def forward(
        self, element: Int[torch.Tensor, "n_atoms"]
    ) -> Float[torch.Tensor, "n_atoms"]:
        """Energy of the element of each atom."""
        return self.at_shifts[element, 0]


# the modules are named after the instructions of tensorpotential
# pylint: disable=invalid-name,too-many-instance-attributes
class GRACE(PretrainedModel[Config]):
    """Total energy of crystal structures predicted by GRACE-2L-OAM-L.

    The model computes in double precision, as the published weights.

    GRACE is under the Academic Software Licence: for academic,
    non-commercial use only.

    Examples:
        >>> model = GRACE()
        >>> items = [Structures.diamond(), Structures.zincblende()]
        >>> structures = model.transform()(Structures.collate(items))
        >>> with torch.no_grad():
        ...     energy = model(structures)
        >>> energy.shape, energy.dtype
        (torch.Size([2]), torch.float64)
    """

    CONFIG = Config
    ENERGY = True

    atomic_numbers: torch.Tensor

    def __init__(self, config: Config | None = None):
        super().__init__(config)
        network = self.config.model
        first, second = network.first, network.second
        tables = network.tables()
        elements = len(network.elements)
        neighbours = network.avg_num_neighbors
        c1, c2, b = first.channels, second.channels, second.b.channels

        self.register_buffer(
            "atomic_numbers",
            torch.tensor(network.atomic_numbers()),
            persistent=False,
        )

        self.Z = ChemicalEmbedding(elements, network.embedding_size)
        radial = (network.radial_basis, network.radial_hidden)
        self.R = RadialFunctions(*radial, c1, network.max_degree)
        self.R1 = RadialFunctions(*radial, c2, network.max_degree)

        # first layer
        self.A = SingleParticleBasis(network.embedding_size, c1, neighbours)
        self.A1 = Collector(tables.A1, c1, c1, c1)
        self.AA = Product(tables.AA)
        self.AA1 = Collector(tables.AA1, c1, c1, c1)
        self.AAA = Product(tables.AAA)
        self.AA2 = Collector(tables.AA1, c1, c1, c1)
        self.AAAA = Product(tables.AAAA)
        products = [("A", c1), ("AA", c1), ("AAA", c1), ("AAAA", c1)]
        self.I1 = Reduction(tables.I1, first.i1, products, elements)
        self.I = Reduction(tables.I, first.i, [("I1", first.i1.channels)], elements)
        self.rho = Reduction(tables.rho, first.rho, products, elements)
        self.I_nl_LN = RMSNorm(first.rho.channels, network.norm_epsilon, True)

        # second layer
        self.B0 = SingleParticleBasis(network.embedding_size, c2, neighbours)
        self.YI = Message(tables.YI, len(tables.I.functions), neighbours)
        self.B = Reduction(tables.B, second.b, [("YI", c2), ("B0", c2)], elements)
        self.B1 = Collector(tables.B1, b, b, b)
        self.BB = Product(tables.BB)
        self.BB1 = Collector(tables.BB1, b, b, b)
        self.BBB = Product(tables.BBB)
        self.BB2 = Collector(tables.BB1, b, b, b)
        self.BBBB = Product(tables.BBBB)
        products = [("B", b), ("BB", b), ("BBB", b), ("BBBB", b)]
        self.I2 = Reduction(tables.I2, second.i2, products, elements)
        self.I_0_LN = RMSNorm(second.i2.channels, network.norm_epsilon, False)

        self.LinMLPOut2ScalarTarget = Readout(
            first.rho.channels, network.readout_hidden
        )
        self.TrainableShiftTarget = Shift(elements)

    def load_checkpoint(
        self, name: str, cache: str | os.PathLike | None = None
    ) -> None:
        """Download the archive of the weights listed in config.yaml and load them.

        Raises:
            InvalidWeights: If the archive does not have the checkpoint and the
                instructions of a GRACE-2L-OAM-L model.
        """
        (path,) = download("grace", name, cache)
        members = self.config.upstream.members

        files = {}
        with tarfile.open(path) as archive:
            for member in (members.index, members.data, members.instructions):
                try:
                    content = archive.extractfile(member)
                except KeyError as e:
                    raise InvalidWeights(f"{path} has no {member}") from e
                if content is None:
                    raise InvalidWeights(f"{member} of {path} is not a file")
                files[member] = content.read()

        try:
            variables = read_bundle(files[members.index], files[members.data])
        except InvalidBundle as e:
            raise InvalidWeights(str(e)) from e

        self.load_pretrained(variables, yaml.safe_load(files[members.instructions]))

    def load_pretrained(
        self,
        variables: Mapping[str, np.ndarray],
        instructions: Mapping[str, Mapping[str, object]],
    ) -> None:
        """Load the variables of a checkpoint of GRACE-2L-OAM-L.

        Args:
            variables: Variables of the checkpoint of TensorFlow, by name.
            instructions: Instructions of tensorpotential and their arguments,
                the content of model.yaml.

        Raises:
            InvalidWeights: If the instructions are not the ones of the model,
                with the same arguments and elements, or if parameters are
                missing, unknown or of another shape.
        """
        self.check_instructions(instructions)

        upstream = self.config.upstream
        parameters = {}
        for variable, values in variables.items():
            name = upstream.parameter_name(variable)
            if name is not None:
                parameters[name] = values

        self.check_constants(parameters)
        self.load_parameters(
            {
                name: torch.from_numpy(np.asarray(values, dtype=np.float64))
                for name, values in parameters.items()
                if not name.startswith(self.unused_parameters())
            }
        )

    def check_instructions(
        self, instructions: Mapping[str, Mapping[str, object]]
    ) -> None:
        """Check the instructions of model.yaml against config.yaml.

        Raises:
            InvalidWeights: If an instruction is missing or added, if one of
                its arguments has another value, or if the elements differ.
        """
        expected = self.config.upstream.instructions
        if set(instructions) != set(expected):
            different = sorted(set(instructions) ^ set(expected))
            raise InvalidWeights(f"instructions of another model: {different}")

        for name, arguments in expected.items():
            different = different_arguments(instructions[name], arguments)
            if different:
                raise InvalidWeights(f"{name} has other arguments: {different}")

        element_map = instructions["Z"].get("element_map")
        elements = list(self.config.model.elements)
        if element_map != dict(zip(elements, range(len(elements)))):
            raise InvalidWeights("the model has other elements")

    def check_constants(self, parameters: Mapping[str, np.ndarray]) -> None:
        """Check the variables of the checkpoint which are not parameters.

        Raises:
            InvalidWeights: If the elements or the radius are not the ones of
                config.yaml.
        """
        elements = list(self.config.model.elements)
        symbols = parameters.get("Z.element_map_symbols")
        index = parameters.get("Z.element_map_index")
        rc = parameters.get("RadialBasis.basis_function.rc")

        if symbols is None or [bytes(s).decode() for s in symbols] != elements:
            raise InvalidWeights("the checkpoint has other elements")
        if index is None or list(index) != list(range(len(elements))):
            raise InvalidWeights("the checkpoint has another order of the elements")
        radius = self.config.graph.radius
        if rc is None or float(rc) != radius:
            raise InvalidWeights(f"the radius of the checkpoint is not {radius}")

    @classmethod
    def transform(cls, config: Config | None = None) -> Transform:
        """Transform attaching the graph of the model.

        Atoms closer than the radius, 6 Å, are connected, periodic images of
        the atom itself included.

        Args:
            config: Configuration of the model the graph is for. The one of
                config.yaml by default.
        """
        graph = (config or Config.load()).graph

        return Compose([AddRadiusGraph(graph.radius, self_images=True)])

    def bonds(
        self, structures: Structures
    ) -> tuple[Graph, Float[torch.Tensor, "n_edges 3"]]:
        """Graph of the structures and bond of each edge in Å, in double precision.

        The receiver of an edge is the central atom, and the bond goes from it
        to its neighbour, the sender: the bond vector of tensorpotential.

        Raises:
            ValueError: If the structures have no graph.
        """
        self.check_graphs(structures)
        graph = attached_graph(structures, self)
        x = structures.x.double()

        # the sender is at its position, the receiver at its position plus the
        # shift of the edge
        fractional = (
            graph.unpool_senders(x) - graph.unpool_receivers(x) - graph.edge_shift
        )
        bonds = cartesian(fractional, structures.lattice.double(), graph.edge_batch)

        return graph, bonds

    # one variable per feature of tensorpotential
    # pylint: disable-next=too-many-locals
    def forward(self, structures: Structures) -> Float[torch.Tensor, "n_struct"]:
        """Predict the total energy of each structure in eV, in double precision.

        Raises:
            ValueError: If a structure has an element the model does not know.
        """
        element = element_index(structures.z, element_table(self.atomic_numbers))
        network = self.config.model

        graph, bonds = self.bonds(structures)
        length = (bonds.square().sum(dim=-1) + network.length_epsilon).sqrt()
        harmonics = real_spherical_harmonics(bonds, network.max_degree).unsqueeze(1)
        basis = chebyshev_basis(
            length, self.config.graph.radius, network.radial_basis, network.cutoff_power
        )
        embedding = self.Z(element)

        # first layer
        edges = self.R(basis) * harmonics
        a = self.A(graph, edges, embedding)
        a1 = self.A1(a, a)
        aa = self.AA(a1, a1)
        aaa = self.AAA(self.AA1(aa, a), a)
        aa2 = self.AA2(aa, a)
        aaaa = self.AAAA(aa2, aa2)
        products = (a, aa, aaa, aaaa)
        i = self.I([self.I1(products, element)], element)
        first = self.I_nl_LN(self.rho(products, element))

        # second layer
        edges = self.R1(basis) * harmonics
        b = self.B(
            [self.YI(graph, edges, i), self.B0(graph, edges, embedding)], element
        )
        b1 = self.B1(b, b)
        bb = self.BB(b1, b1)
        bbb = self.BBB(self.BB1(bb, b), b)
        bb2 = self.BB2(bb, b)
        bbbb = self.BBBB(bb2, bb2)
        second = self.I_0_LN(self.I2((b, bb, bbb, bbbb), element))

        per_atom = self.LinMLPOut2ScalarTarget(first, second)
        per_atom = per_atom + self.TrainableShiftTarget(element)

        return graph.aggregate_nodes_to_structures(per_atom)
