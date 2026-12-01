# Derived from nequip (https://github.com/mir-group/nequip), version 0.15.0,
# Copyright (c) 2021 The President and Fellows of Harvard College, (c) 2025
# The NequIP Developers, MIT license (see LICENSE in this directory), and from
# e3nn (https://github.com/e3nn/e3nn, MIT license) through
# torchms.models.layers.e3nn.
#
# Changes: this file is a rewrite of the energy prediction of the NequIP
# foundation models, for inference only. Forces, stress and virials
# (ForceStressOutput), the kernels of OpenEquivariance and cuEquivariance, the
# ghost atoms of LAMMPS, compilation, training and the conversion from ASE are
# removed. The package of the weights is read without nequip and e3nn, graphs
# are built by torchms.graph, and batches are torchms Structures.
"""Energy prediction of the pretrained NequIP-OAM models, S, M, L and XL.

NequIP needs the pairs of atoms closer than 6 Å (4.5 Å for S): there are no
triplets in its graph. Its features are equivariant: scalars, vectors and
tensors up to l = 4 for XL. In each of its layers (six for XL), an atom sums
over its neighbours the tensor product of their features with the spherical
harmonics of the direction of the edge, with weights given by a network of
the length of the edge; a linear layer, a
self-connection which depends on the element, and a gate follow. The energy of
an atom is a linear read-out of the scalars of the last layer, scaled and
shifted per element, plus the repulsion of Ziegler, Biersack and Littmark
between the nuclei.

The modules are named as nequip names them (layer0_convnet.conv.linear_1...),
whose names are the ones of the tensors of the package.

Weights are the ones published by the developers of nequip, see config.yaml:
a package of torch.package, read by torchms.models.estimator.reader without
nequip and e3nn. The network computes in single precision, as the published
model; the geometry, the scales and shifts of the energy and the repulsion in
double precision, as nequip.
"""

from __future__ import annotations

import math
import os
import pickle
from typing import Any, Mapping

import torch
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
from torchms.models.estimator.reader import (
    Placeholder,
    module_tensors,
    package_member,
    read_package,
)
from torchms.models.estimator.weights import download
from torchms.models.layers.basis import polynomial_cutoff, spherical_harmonics
from torchms.models.layers.e3nn import (
    Gate,
    Instruction,
    Irreps,
    Linear,
    TensorProduct,
)
from torchms.models.nequip.config import Config, LayerIrreps, NetworkConfig, ZBLConfig


class EdgeLengthNormalizer(nn.Module):
    """Length of the edges divided by the radius (edge_norm)."""

    _rmax_recip: torch.Tensor

    def __init__(self, radius: float):
        super().__init__()
        self.register_buffer(
            "_rmax_recip", torch.tensor(1.0 / radius, dtype=torch.float64)
        )

    def forward(self, length: Float[torch.Tensor, "n"]) -> Float[torch.Tensor, "n"]:
        """Normalized length, in double precision."""
        return length * self._rmax_recip


class BesselEdgeLengthEncoding(nn.Module):
    """Bessel functions of the normalized length (bessel_encode).

    Their frequencies are trainable.

    sinc(w x) w for x the length divided by the radius: sin(pi w x) / (pi x).
    """

    def __init__(self, num_bessels: int):
        super().__init__()
        self.bessel_weights = nn.Parameter(
            torch.linspace(
                1.0, num_bessels, num_bessels, dtype=torch.float64
            ).unsqueeze(0)
        )

    def forward(
        self, x: Float[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n num_bessels"]:
        """Functions of the normalized length, in double precision."""
        return torch.sinc(x.unsqueeze(-1) * self.bessel_weights) * self.bessel_weights


class TypeEmbed(nn.Module):
    """Embedding of the type of an atom (type_embed)."""

    def __init__(self, num_types: int, size: int):
        super().__init__()
        self.embed_module = nn.Embedding(num_types, size)

    def forward(
        self, element: Int[torch.Tensor, "n_atoms"]
    ) -> Float[torch.Tensor, "n_atoms size"]:
        """Embedding of the type of each atom."""
        return self.embed_module(element)


class ScalarLinearLayer(nn.Module):
    """Linear layer without bias whose weights are scaled by a constant."""

    def __init__(self, num_in: int, num_out: int, alpha: float):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(num_in, num_out).uniform_(-math.sqrt(3), math.sqrt(3))
        )
        self.alpha = alpha

    def forward(self, x: Float[torch.Tensor, "n i"]) -> Float[torch.Tensor, "n o"]:
        """x times the scaled weights."""
        return x @ (self.weight * self.alpha)


class ScalarMLPFunction(nn.Module):
    """Network of scalars without bias, SiLU between its layers.

    The weights of a layer are scaled by gain / sqrt(fan-in), the gain sqrt(2)
    after an activation, 1 for the first layer: nequip's initialization
    preserving the variance of the activations.
    """

    def __init__(self, dims: list[int], nonlinear: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        for layer, (num_in, num_out) in enumerate(zip(dims, dims[1:])):
            gain = math.sqrt(2.0) if nonlinear and layer > 0 else 1.0
            layers.append(ScalarLinearLayer(num_in, num_out, gain / math.sqrt(num_in)))
            if nonlinear and layer < len(dims) - 2:
                layers.append(nn.SiLU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Float[torch.Tensor, "n i"]) -> Float[torch.Tensor, "n o"]:
        """Output of the network."""
        return self.mlp(x)


class TensorProductScatter(nn.Module):
    """Tensor products of the features of the neighbours with the harmonics, summed."""

    def __init__(self, product: TensorProduct):
        super().__init__()
        self.tp = product

    def forward(
        self,
        graph: Graph,
        features: Float[torch.Tensor, "n_atoms f"],
        harmonics: Float[torch.Tensor, "n_edges h"],
        weights: Float[torch.Tensor, "n_edges w"],
    ) -> Float[torch.Tensor, "n_atoms g"]:
        """Sum over its neighbours of the messages to each atom.

        Args:
            graph: Graph of the structures, the receiver of an edge its centre.
            features: Features of each atom.
            harmonics: Harmonics of the direction of each edge.
            weights: Weights of the tensor product on each edge.
        """
        messages = self.tp(graph.unpool_senders(features), harmonics, weights)
        return graph.aggregate_edges_to_nodes(messages)


def interaction_paths(
    irreps: LayerIrreps, harmonics: Irreps
) -> tuple[Irreps, list[Instruction]]:
    """Paths of the tensor product of an interaction, as nequip builds them.

    Every term of the features times every harmonic gives the representations
    of their product which the interaction gives; the terms of the result
    are sorted by representation.

    Examples:
        >>> layer = Config.load().model.layer(0)
        >>> middle, paths = interaction_paths(layer, Irreps.spherical_harmonics(4))
        >>> str(middle), len(paths)
        ('32x0e+32x1o+32x2e+32x3o+32x4e', 5)
    """
    terms, paths = [], []
    for i, (mul, ir_in) in enumerate(irreps.inputs):
        for j, (_, ir_edge) in enumerate(harmonics):
            for ir_out in ir_in * ir_edge:
                if ir_out in irreps.interaction:
                    paths.append((i, j, len(terms)))
                    terms.append((mul, ir_out))
    middle, places = Irreps(tuple(terms)).sort()

    return middle, [Instruction(i, j, places[k], "uvu") for i, j, k in paths]


class InteractionBlock(nn.Module):
    """Messages from the neighbours, linear layers and self-connection (conv)."""

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def __init__(
        self,
        irreps: LayerIrreps,
        harmonics: Irreps,
        attributes: Irreps,
        network: NetworkConfig,
    ):
        super().__init__()
        middle, paths = interaction_paths(irreps, harmonics)
        self.scatter_norm_factor = network.scatter_norm_factor

        self.linear_1 = Linear(irreps.inputs, irreps.inputs)
        self.tp_scatter = TensorProductScatter(
            TensorProduct(
                irreps.inputs, harmonics, middle, paths, internal_weights=False
            )
        )
        self.edge_mlp = ScalarMLPFunction(
            [
                network.num_bessels,
                network.radial_hidden,
                self.tp_scatter.tp.weight_numel,
            ]
        )
        self.linear_2 = Linear(middle.simplify(), irreps.interaction)
        self.sc = (
            TensorProduct(
                irreps.inputs,
                attributes,
                irreps.interaction,
                [
                    Instruction(i, j, k, "uvw")
                    for i, (_, ir_in) in enumerate(irreps.inputs)
                    for j, (_, ir_attr) in enumerate(attributes)
                    for k, (_, ir_out) in enumerate(irreps.interaction)
                    if ir_out in ir_in * ir_attr
                ],
                internal_weights=True,
            )
            if irreps.self_connection
            else None
        )

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def forward(
        self,
        graph: Graph,
        features: Float[torch.Tensor, "n_atoms f"],
        attributes: Float[torch.Tensor, "n_atoms a"],
        harmonics: Float[torch.Tensor, "n_edges h"],
        embedding: Float[torch.Tensor, "n_edges b"],
    ) -> Float[torch.Tensor, "n_atoms g"]:
        """Features of the interaction, before the gate.

        Args:
            graph: Graph of the structures, the receiver of an edge its centre.
            features: Features of each atom.
            attributes: Embedding of the type of each atom.
            harmonics: Harmonics of the direction of each edge.
            embedding: Embedding of the length of each edge.
        """
        x = self.linear_1(features) * self.scatter_norm_factor
        x = self.tp_scatter(graph, x, harmonics, self.edge_mlp(embedding))
        x = self.linear_2(x)
        if self.sc is not None:
            x = x + self.sc(features, attributes)
        return x


class ConvNetLayer(nn.Module):
    """A layer of NequIP: interaction, then gate."""

    def __init__(
        self,
        irreps: LayerIrreps,
        harmonics: Irreps,
        attributes: Irreps,
        network: NetworkConfig,
    ):
        super().__init__()
        self.conv = InteractionBlock(irreps, harmonics, attributes, network)
        self.equivariant_nonlin = Gate(irreps.scalars, irreps.gated, network.activation)

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def forward(
        self,
        graph: Graph,
        features: Float[torch.Tensor, "n_atoms f"],
        attributes: Float[torch.Tensor, "n_atoms a"],
        harmonics: Float[torch.Tensor, "n_edges h"],
        embedding: Float[torch.Tensor, "n_edges b"],
    ) -> Float[torch.Tensor, "n_atoms g"]:
        """Features of the atoms after the layer, see InteractionBlock.forward."""
        return self.equivariant_nonlin(
            self.conv(graph, features, attributes, harmonics, embedding)
        )


class ScalarMLP(nn.Module):
    """Energy of each atom, linear in its scalars (per_atom_energy_readout)."""

    def __init__(self, num_scalars: int):
        super().__init__()
        self.mlp_module = ScalarMLPFunction([num_scalars, 1], nonlinear=False)

    def forward(self, x: Float[torch.Tensor, "n f"]) -> Float[torch.Tensor, "n"]:
        """Energy of each atom, in single precision."""
        return self.mlp_module(x)[:, 0]


class PerTypeScaleShift(nn.Module):
    """Energy of each atom scaled and shifted per type, in double precision."""

    scales: torch.Tensor
    shifts: torch.Tensor

    def __init__(self, num_types: int):
        super().__init__()
        self.register_buffer("scales", torch.ones(num_types, 1, dtype=torch.float64))
        self.register_buffer("shifts", torch.zeros(num_types, 1, dtype=torch.float64))

    def forward(
        self, energy: Float[torch.Tensor, "n"], element: Int[torch.Tensor, "n"]
    ) -> Float[torch.Tensor, "n"]:
        """shift + scale * energy, by the type of each atom."""
        return torch.addcmul(
            self.shifts[element, 0], self.scales[element, 0], energy.double()
        )


class ZBL(nn.Module):
    """Repulsion of Ziegler, Biersack and Littmark between the nuclei (pair_potential).

    Half of the energy of an edge goes to its centre: the edges of a graph go
    both ways.
    """

    atomic_numbers: torch.Tensor
    _qqr2exesquare: torch.Tensor

    def __init__(self, config: ZBLConfig, atomic_numbers: tuple[int, ...]):
        super().__init__()
        self.config = config
        # in single precision, as nequip
        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers, dtype=torch.float32)
        )
        self.register_buffer(
            "_qqr2exesquare", torch.tensor(config.coulomb, dtype=torch.float64) * 0.5
        )

    def forward(
        self,
        graph: Graph,
        element: Int[torch.Tensor, "n_atoms"],
        length: Float[torch.Tensor, "n_edges"],
        cutoff: Float[torch.Tensor, "n_edges"],
    ) -> Float[torch.Tensor, "n_atoms"]:
        """Repulsion energy of each atom in eV, in double precision.

        Args:
            graph: Graph of the structures, the receiver of an edge its centre.
            element: Type of each atom.
            length: Length of each edge, in double precision.
            cutoff: Cutoff of each edge.
        """
        z = self.atomic_numbers[element]
        zi, zj = graph.unpool_receivers(z), graph.unpool_senders(z)
        zbl = self.config

        x = (zi.pow(zbl.power) + zj.pow(zbl.power)) * length / zbl.screening_length
        psi = sum(c * torch.exp(d * x) for c, d in zip(zbl.coefficients, zbl.exponents))
        energy = self._qqr2exesquare * ((zi * zj) / length) * psi
        assert isinstance(energy, torch.Tensor)

        return graph.aggregate_edges_to_nodes(energy * cutoff)


def irreps_of(placeholder: Any) -> str:
    """Representations of a pickled Irreps of e3nn, "32x0e+8x1o".

    Raises:
        InvalidWeights: If the object is not one.
    """
    try:
        (terms,) = placeholder.args
        names = []
        for term in terms:
            ((mul, irrep),) = term.args
            ((degree, parity),) = irrep.args
            names.append(f"{mul}x{degree}{'e' if parity == 1 else 'o'}")
    except (AttributeError, TypeError, ValueError) as e:
        raise InvalidWeights("not representations of e3nn") from e
    return "+".join(names)


class NequIP(PretrainedModel[Config]):  # pylint: disable=too-many-instance-attributes
    """Total energy of crystal structures predicted by NequIP-OAM.

    NequIP-OAM-XL by default; the other sizes, S, M and L, with their weights:
    NequIP.from_pretrained("nequip-oam-s"). The graph of a size is
    NequIP.transform(model.config): the one of S has a radius of 4.5 Å.

    The network computes in single precision, the energy in double precision.

    Examples:
        >>> model = NequIP()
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
        num_types = len(network.elements)
        self.register_buffer(
            "atomic_numbers", torch.tensor(network.atomic_numbers()), persistent=False
        )
        harmonics = network.harmonics()
        attributes = Irreps.parse(f"{network.embedding_size}x0e")

        self.edge_norm = EdgeLengthNormalizer(self.config.graph.radius)
        self.bessel_encode = BesselEdgeLengthEncoding(network.num_bessels)
        self.type_embed = TypeEmbed(num_types, network.embedding_size)
        self.layers = [f"layer{layer}_convnet" for layer in range(network.num_layers)]
        for layer, name in enumerate(self.layers):
            self.add_module(
                name,
                ConvNetLayer(network.layer(layer), harmonics, attributes, network),
            )
        last = network.layer(network.num_layers - 1)
        self.per_atom_energy_readout = ScalarMLP(last.outputs.dim)
        self.per_type_energy_scale_shift = PerTypeScaleShift(num_types)
        self.pair_potential = ZBL(network.zbl, network.atomic_numbers())

    @classmethod
    def for_weights(cls, name: str | None = None) -> NequIP:
        """Model of the size of some weights, before they are loaded.

        Args:
            name: Name of the weights, see Config.for_weights. The default
                ones, NequIP-OAM-XL, if None.

        Examples:
            >>> model = NequIP.for_weights("nequip-oam-s")
            >>> model.config.graph.radius, len(model.layers)
            (4.5, 2)
        """
        config = Config.load()

        return cls(config if name is None else config.for_weights(name))

    def load_checkpoint(
        self, name: str, cache: str | os.PathLike | None = None
    ) -> None:
        """Download the package of the weights listed in config.yaml and load it.

        Raises:
            InvalidWeights: If the package is not the one of the size of the model.
        """
        (path,) = download("nequip", name, cache)
        upstream = self.config.upstream
        try:
            model = read_package(path, upstream.pickle)
            metadata = yaml.safe_load(package_member(path, upstream.metadata))
        except pickle.UnpicklingError as e:
            raise InvalidWeights(f"{path}: {e}") from e

        self.load_pretrained(model, metadata)

    def load_pretrained(self, model: Any, metadata: Mapping[str, Any]) -> None:
        """Load the pickled model of a package of NequIP-OAM of the size of the model.

        Args:
            model: The pickled model, with placeholders, see read_package.
            metadata: The metadata of the package.

        Raises:
            InvalidWeights: If the package was written by other versions, for
                other types, if its modules or their representations are not
                the ones of the model, or if parameters are missing, unknown
                or of another shape.
        """
        upstream, network = self.config.upstream, self.config.model

        different = different_arguments(metadata.get("versions", {}), upstream.versions)
        if different:
            raise InvalidWeights(f"package of other versions: {different}")
        types = metadata.get("atom_types", {})
        if [types.get(i) for i in range(len(types))] != list(network.elements):
            raise InvalidWeights("the package has other types")

        try:
            tensors, modules = module_tensors(model)
        except pickle.UnpicklingError as e:
            raise InvalidWeights(str(e)) from e
        self.check_modules(modules)

        prefix = upstream.prefix
        self.load_parameters(
            {
                name[len(prefix) :]: tensor
                for name, tensor in tensors.items()
                if name.startswith(prefix)
                and tensor.numel() > 0
                and not name.endswith(upstream.dropped_buffers)
            }
        )
        expected = torch.tensor(network.atomic_numbers(), dtype=torch.float32)
        if not torch.equal(self.pair_potential.atomic_numbers.cpu(), expected):
            raise InvalidWeights("the repulsion has other atomic numbers")

    def check_modules(self, modules: Mapping[str, Placeholder]) -> None:
        """Check the classes and the representations of the pickled modules.

        Raises:
            InvalidWeights: If a module is missing, added or of another class,
                or if a layer has other representations.
        """
        upstream, network = self.config.upstream, self.config.model
        root = upstream.prefix.rstrip(".")
        classes = upstream.module_classes(network.num_layers)

        children = {
            name[len(root) + 1 :]
            for name in modules
            if name.startswith(root + ".") and "." not in name[len(root) + 1 :]
        }
        expected_children = {name for name in classes if name and "." not in name}
        if children != expected_children:
            raise InvalidWeights(
                f"modules of another model: {sorted(children ^ expected_children)}"
            )

        for name, path in classes.items():
            module = modules.get(f"{root}.{name}" if name else root)
            if module is None or module.path != path:
                found = None if module is None else module.path
                raise InvalidWeights(f"{name or 'the network'} is {found}, not {path}")
        if f"{root}.layer0_convnet.conv.sc" in modules:
            raise InvalidWeights("the first layer has a self-connection")

        harmonics = irreps_of(modules[f"{root}.spharm"].attributes()["irreps_edge_sh"])
        if harmonics != str(network.harmonics()):
            raise InvalidWeights(f"harmonics {harmonics}, not {network.harmonics()}")

        for layer, name in enumerate(self.layers):
            irreps = network.layer(layer)
            linear = modules[f"{root}.{name}.conv.linear_2"].attributes()
            found = (
                irreps_of(
                    modules[f"{root}.{name}.conv.linear_1"].attributes()["irreps_in"]
                ),
                irreps_of(linear["irreps_out"]),
            )
            if found != (str(irreps.inputs), str(irreps.interaction)):
                raise InvalidWeights(f"{name} has the representations {found}")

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
        """Graph of the structures and vector of each edge in Å, in double precision.

        The receiver of an edge is the central atom, and the vector goes from
        it to its neighbour, the sender: the edge vector of nequip.

        Raises:
            ValueError: If the structures have no graph.
        """
        self.check_graphs(structures)
        graph = attached_graph(structures, self)
        x = structures.x.double()

        fractional = (
            graph.unpool_senders(x) - graph.unpool_receivers(x) - graph.edge_shift
        )
        bonds = cartesian(fractional, structures.lattice.double(), graph.edge_batch)

        return graph, bonds

    def forward(self, structures: Structures) -> Float[torch.Tensor, "n_struct"]:
        """Predict the total energy of each structure in eV, in double precision.

        Raises:
            ValueError: If a structure has an element the model does not know.
        """
        element = element_index(structures.z, element_table(self.atomic_numbers))
        network = self.config.model

        graph, bonds = self.bonds(structures)
        length = bonds.norm(dim=-1)
        dtype = self.type_embed.embed_module.weight.dtype

        harmonics = spherical_harmonics(bonds, network.max_degree).to(dtype)
        x = self.edge_norm(length)
        cutoff = polynomial_cutoff(x, 1.0, network.cutoff_power).to(dtype)
        embedding = self.bessel_encode(x).to(dtype) * cutoff.unsqueeze(-1)
        embedding = network.edge_factor * embedding

        attributes = self.type_embed(element)
        features = attributes
        for name in self.layers:
            layer = getattr(self, name)
            features = layer(graph, features, attributes, harmonics, embedding)

        energy = self.per_atom_energy_readout(features)
        energy = self.per_type_energy_scale_shift(energy, element)
        energy = energy + self.pair_potential(graph, element, length, cutoff)

        return graph.aggregate_nodes_to_structures(energy)
