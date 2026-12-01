"""Forces and stress of an energy model, by differentiation of its energy.

A model of the total energy is conservative: the force on an atom is minus
the derivative of the energy with respect to its position, and the stress of
a cell is the derivative of the energy with respect to a strain of the cell,
divided by its volume.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch
from jaxtyping import Float

from torchms.data.batching import Structures
from torchms.graph.geometry import cartesian


@dataclass(frozen=True)
class Prediction:
    """Energy, forces and stress of a batch of structures.

    Attributes:
        energy: Total energy of each structure in eV, shape (n_struct,).
        forces: Force on each atom in eV/Å, shape (n_atoms, 3).
        stress: Stress of each cell in eV/Å³, shape (n_struct, 3, 3),
            symmetric, positive when the cell is stretched (the convention of
            ASE: the pressure is minus a third of its trace). None when it was
            not asked for.
    """

    energy: Float[torch.Tensor, "n_struct"]
    forces: Float[torch.Tensor, "n_atoms 3"]
    stress: Float[torch.Tensor, "n_struct 3 3"] | None


def energy_forces_stress(
    energy: Callable[[Structures], Float[torch.Tensor, "n_struct"]],
    structures: Structures,
    stress: bool = False,
) -> Prediction:
    """Energy of structures, the forces on their atoms and the stress of their cells.

    The positions and a strain of each cell are the variables the energy is
    differentiated with respect to: the cell L becomes L (I + ε) and the
    positions r become r (I + ε), the fractional coordinates do not change.
    At ε = 0, the forces are -dE/dr and the stress (dE/dε) / V.

    Args:
        energy: Energy of each structure in eV, from structures without graph:
            it builds the graph it reads from the given coordinates, so that
            the energy is differentiable with respect to them.
        structures: Batch of structures. Its graph and tuples of edges, which
            are not differentiable with respect to the new coordinates, are not
            used.
        stress: Whether to compute the stress. Only for structures periodic
            along their three lattice vectors.

    Returns:
        Energy, forces and stress, without gradient, the forces and the stress
        in the dtype of the coordinates.

    Raises:
        ValueError: If the stress of a structure which is not periodic along
            its three lattice vectors is asked for.

    Examples:
        A harmonic energy of the distance of the atoms to the origin, in a
        large cell: the forces pull them back to it.

        >>> def harmonic(structures):
        ...     return (structures.positions() ** 2).sum().reshape(1)
        >>> structures = Structures(
        ...     lattice=torch.eye(3).unsqueeze(0) * 10.0,
        ...     x=torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.2, 0.0]]),
        ...     z=torch.tensor([1, 1]),
        ... )
        >>> prediction = energy_forces_stress(harmonic, structures, stress=True)
        >>> prediction.forces
        tensor([[-2., -0., -0.],
                [-0., -4., -0.]])
        >>> torch.diagonal(prediction.stress[0]) * 1000
        tensor([2., 8., 0.])
    """
    if stress and not bool(structures.pbc.all()):
        raise ValueError(
            "the stress is only defined for structures periodic along their "
            "three lattice vectors"
        )

    lattice = structures.lattice.detach()
    batch = structures.batch

    with torch.enable_grad():
        positions = structures.positions().detach().requires_grad_(True)
        strain = torch.zeros_like(lattice, requires_grad=stress)
        identity = torch.eye(3, dtype=lattice.dtype, device=lattice.device)

        # fractional coordinates, which the strain does not change: the
        # positions follow the cell
        # pylint: disable-next=not-callable
        x = cartesian(positions, torch.linalg.inv(lattice), batch)
        strained = replace(
            structures.without_graphs(), x=x, lattice=lattice @ (identity + strain)
        )

        energies = energy(strained)
        variables = (positions, strain) if stress else (positions,)
        gradients = torch.autograd.grad(energies.sum(), variables)

    virial: torch.Tensor | None = None
    if stress:
        derivative = gradients[1]
        volume = torch.linalg.det(lattice).abs()  # pylint: disable=not-callable
        virial = (derivative + derivative.transpose(1, 2)) / 2 / volume[:, None, None]

    return Prediction(energies.detach(), -gradients[0], virial)
