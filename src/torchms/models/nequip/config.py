"""Configuration of NequIP: the fields of config.yaml, in this directory."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from torchms.data.constants import symbol_to_number
from torchms.models.estimator.config import YamlConfig
from torchms.models.layers.e3nn import Irrep, Irreps


@dataclass(frozen=True)
class GraphConfig:
    """Graph of the model.

    Args:
        radius: Atoms closer than this radius are connected, in Å.
    """

    radius: float


@dataclass(frozen=True)
class ZBLConfig:
    """Repulsion of Ziegler, Biersack and Littmark between the nuclei.

    E = coulomb / 2 * Zi Zj / r * sum_k c_k exp(d_k x) for each edge, with
    x = (Zi^power + Zj^power) r / screening_length.

    Args:
        power: Exponent of the atomic numbers in the screening length.
        screening_length: In Å.
        coefficients: c_k.
        exponents: d_k.
        coulomb: e² / (4 π ε0), in eV Å.
    """

    power: float
    screening_length: float
    coefficients: tuple[float, ...]
    exponents: tuple[float, ...]
    coulomb: float


@dataclass(frozen=True)
class LayerIrreps:
    """Representations of the features of one layer.

    Args:
        inputs: Features the layer receives.
        interaction: Features of the interaction, which the gate receives:
            the scalars, one gate per gated representation, the gated ones.
        scalars: Scalars of the output.
        gated: Other representations of the output.
        self_connection: Whether the layer adds a self-connection.
    """

    inputs: Irreps
    interaction: Irreps
    scalars: Irreps
    gated: Irreps
    self_connection: bool

    @property
    def outputs(self) -> Irreps:
        """Features the layer gives."""
        return Irreps(self.scalars.terms + self.gated.terms)


@dataclass(frozen=True)
class NetworkConfig:  # pylint: disable=too-many-instance-attributes
    """Hyperparameters of the network.

    Args:
        elements: Symbols of the elements, in the order of the types.
        embedding_size: Size of the embedding of a type, the features of the
            first layer.
        max_degree: Largest degree l of the harmonics of the edges.
        parity: Whether the harmonics of odd degrees are odd, their parity;
            without, every representation is even.
        num_layers: Number of layers.
        features: Features of the atoms after each layer but the last.
        last_features: Features after the last layer, scalars.
        num_bessels: Bessel functions of the length of an edge.
        cutoff_power: Power of the polynomial cutoff.
        edge_factor: Factor of the embedding of the edges.
        radial_hidden: Hidden layer of the network of the weights of an edge.
        scatter_norm_factor: 1 / sqrt of the mean number of neighbours.
        activation: Constant of the normalized SiLU of e3nn.
        zbl: Repulsion between the nuclei.
    """

    elements: tuple[str, ...]
    embedding_size: int
    max_degree: int
    parity: bool
    num_layers: int
    features: str
    last_features: str
    num_bessels: int
    cutoff_power: int
    edge_factor: float
    radial_hidden: int
    scatter_norm_factor: float
    activation: float
    zbl: ZBLConfig

    def atomic_numbers(self) -> tuple[int, ...]:
        """Atomic number of each type of the model.

        Examples:
            >>> Config.load().model.atomic_numbers()[-3:]  # U, Np, Pu
            (92, 93, 94)
        """
        return tuple(symbol_to_number(symbol) for symbol in self.elements)

    def harmonics(self) -> Irreps:
        """Representations of the harmonics of the edges.

        Examples:
            >>> str(Config.load().model.harmonics())
            '1x0e+1x1o+1x2e+1x3o+1x4e'
        """
        return Irreps.spherical_harmonics(self.max_degree, self.parity)

    def layer(self, layer: int) -> LayerIrreps:
        """Representations of the features of a layer.

        The gate needs one scalar per gated representation, given by the
        interaction after the scalars of the output.

        Examples:
            >>> network = Config.load().model
            >>> first = network.layer(0)
            >>> str(first.inputs), str(first.interaction), first.self_connection
            ('32x0e', '544x0e+96x1o+64x2e+32x3o+32x4e', False)
            >>> str(network.layer(5).interaction)
            '320x0e'
        """
        last = layer == self.num_layers - 1
        inputs = Irreps.parse(
            f"{self.embedding_size}x0e" if layer == 0 else self.features
        )
        outputs = Irreps.parse(self.last_features if last else self.features)
        scalar = Irrep(0, 1)
        scalars = Irreps(tuple(term for term in outputs.terms if term[1] == scalar))
        gated = Irreps(tuple(term for term in outputs.terms if term[1] != scalar))

        gates = scalars.terms[0][0] + gated.num_irreps
        interaction = (
            Irreps(((gates, scalar),) + gated.terms) if gated.terms else scalars
        )

        return LayerIrreps(
            inputs=inputs,
            interaction=interaction,
            scalars=scalars,
            gated=gated,
            self_connection=layer > 0,
        )


@dataclass(frozen=True)
class UpstreamConfig:
    """How the package of nequip is read and checked.

    Args:
        pickle: The pickled model in the package.
        metadata: The metadata of the package.
        versions: Versions of the libraries the package was written with.
        prefix: Start of the names of the tensors of the network.
        dropped_buffers: Buffers of e3nn left out, by the end of their name.
        modules: Class of the modules of the network, by name; "{layer}" is
            the name of each layer.
        self_connection: Class of the self-connection of the layers but the
            first one.
    """

    pickle: str
    metadata: str
    versions: dict[str, str]
    prefix: str
    dropped_buffers: tuple[str, ...]
    modules: dict[str, str]
    self_connection: str

    def module_classes(self, num_layers: int) -> dict[str, str]:
        """Class of each module of the network checked, by name.

        Examples:
            >>> classes = Config.load().upstream.module_classes(6)
            >>> classes["layer5_convnet.conv.sc"]
            'e3nn.o3._tensor_product._sub.FullyConnectedTensorProduct'
            >>> "layer0_convnet.conv.sc" in classes
            False
        """
        classes = {}
        for name, path in self.modules.items():
            if "{layer}" not in name:
                classes[name] = path
                continue
            for layer in range(num_layers):
                classes[name.format(layer=f"layer{layer}_convnet")] = path
        for layer in range(1, num_layers):
            classes[f"layer{layer}_convnet.conv.sc"] = self.self_connection

        return classes


@dataclass(frozen=True, kw_only=True)
class Config(YamlConfig):
    """Configuration of NequIP-OAM, the one of config.yaml (XL) by default.

    Args:
        graph: Radius of the graph.
        model: Hyperparameters of the network.
        upstream: How the package of nequip is read and checked.
        variants: What the networks of the other weights change, by name of
            the weights: values of the sections graph, model and upstream
            (versions). See for_weights.
    """

    graph: GraphConfig
    model: NetworkConfig
    upstream: UpstreamConfig
    variants: dict[str, dict[str, dict[str, Any]]]

    def for_weights(self, name: str) -> Config:
        """Configuration of the network of some weights, the default ones of name.

        Args:
            name: Name of weights: the default ones, or a key of variants.

        Raises:
            KeyError: If the weights are neither.

        Examples:
            >>> config = Config.load().for_weights("nequip-oam-s")
            >>> config.default_weights, config.graph.radius, config.model.num_layers
            ('nequip-oam-s', 4.5, 2)
            >>> str(config.model.harmonics()), config.upstream.versions["e3nn"]
            ('1x0e+1x1e', '0.5.6')
            >>> Config.load().for_weights("nequip-oam-xl") == Config.load()
            True
        """
        if name == self.default_weights:
            return self
        if name not in self.variants:
            raise KeyError(f'no network for the weights "{name}"')

        variant = self.variants[name]
        versions = {
            **self.upstream.versions,
            **variant.get("upstream", {}).get("versions", {}),
        }

        return replace(
            self,
            default_weights=name,
            graph=replace(self.graph, **variant.get("graph", {})),
            model=replace(self.model, **variant.get("model", {})),
            upstream=replace(
                self.upstream, versions={k: str(v) for k, v in versions.items()}
            ),
        )
