"""Lennard-Jones potential, an energy model whose minimum and forces are known.

It stands for a pretrained model in the tests of the forces, of the relaxation
and of the dynamics: it is a PretrainedModel of the total energy, given to an
EnergyEstimator, and fast enough for long runs on many structures.
"""

from __future__ import annotations

import dataclasses

import torch
from jaxtyping import Float

from torchms.data import Structures
from torchms.data.augmentation.transforms import Transform
from torchms.graph.transforms import AddRadiusGraph, attached_graph
from torchms.models.estimator.config import YamlConfig
from torchms.models.estimator.pretrained import PretrainedModel


@dataclasses.dataclass(frozen=True, kw_only=True)
class Config(YamlConfig):
    """Parameters of the potential, the ones of argon by default.

    Args:
        epsilon: Depth of the well in eV.
        sigma: Distance at which the energy of a pair is zero, in Å.
        radius: Cutoff radius in Å. The energy of a pair is shifted to be
            zero at the cutoff.
    """

    default_weights: str = "argon"
    epsilon: float = 0.0104
    sigma: float = 3.4
    radius: float = 8.5


class LennardJones(PretrainedModel[Config]):
    """Sum over the pairs of atoms closer than the radius of 4 ε ((σ/r)¹² - (σ/r)⁶),
    shifted to be zero at the radius, in double precision."""

    CONFIG = Config
    ENERGY = True

    def __init__(self, config: Config | None = None):
        super().__init__(Config() if config is None else config)
        self.epsilon = torch.nn.Parameter(
            torch.tensor(self.config.epsilon, dtype=torch.float64), requires_grad=False
        )

    @classmethod
    def transform(cls, config: Config | None = None) -> Transform:
        # an atom interacts with its own periodic images, within the radius in
        # a cell smaller than it
        radius = (Config() if config is None else config).radius
        return AddRadiusGraph(radius, self_images=True)

    def pair(self, distance: torch.Tensor) -> torch.Tensor:
        """Energy of a pair of atoms at a distance, not shifted."""
        ratio6 = (self.config.sigma / distance) ** 6
        return 4 * self.epsilon * (ratio6**2 - ratio6)

    def forward(self, structures: Structures) -> Float[torch.Tensor, "n_struct"]:
        self.check_graphs(structures)
        graph = attached_graph(structures, self)

        distance = graph.edges_distances().double()
        radius = torch.tensor(
            self.config.radius, dtype=torch.float64, device=distance.device
        )
        pair = self.pair(distance) - self.pair(radius)

        # each pair is two edges, one in each direction
        return graph.aggregate_edges_to_structures(pair, "sum") / 2


def fcc(a: float, element: int = 18) -> Structures:
    """Conventional cell of an fcc crystal, 4 atoms, of lattice constant a in Å,
    in double precision."""
    lattice = torch.eye(3, dtype=torch.float64).unsqueeze(0) * a
    x = torch.tensor(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        dtype=torch.float64,
    )
    structures = Structures(lattice=lattice, x=x, z=torch.full((4,), element))

    # the constructor casts the coordinates to single precision
    return dataclasses.replace(structures, lattice=lattice, x=x)


def float64(structures: Structures) -> Structures:
    """Structures in double precision: the constructor casts them to single."""
    return dataclasses.replace(
        structures, lattice=structures.lattice.double(), x=structures.x.double()
    )


def distorted(structures: Structures, seed: int, amount: float = 0.03) -> Structures:
    """Structures in double precision, their cells sheared and their atoms moved."""
    structures = float64(structures)
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(structures), 3, 3, generator=generator, dtype=torch.float64)
    displacement = torch.randn(
        structures.x.shape, generator=generator, dtype=torch.float64
    )
    identity = torch.eye(3, dtype=torch.float64)

    return dataclasses.replace(
        structures,
        lattice=structures.lattice @ (identity + amount * noise),
        x=structures.x + amount * displacement,
    )
