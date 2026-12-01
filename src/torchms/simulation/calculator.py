"""ASE calculator of the energy, the forces and the stress of an EnergyEstimator.

The optimizers, filters and integrators of ASE then run with the models of
torchms, one structure at a time. Requires ase (pip install torchms[ase]).

```python
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE

atoms.calc = TorchmsCalculator(EnergyEstimator(OrbV3.from_pretrained()))
FIRE(FrechetCellFilter(atoms)).run(fmax=0.05)
```
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import torch

from torchms.data.batching import Structures
from torchms.extras import missing_extra
from torchms.models.estimator.energy import EnergyEstimator

try:
    from ase import Atoms
    from ase.calculators.calculator import Calculator, all_changes
except ModuleNotFoundError as error:
    if error.name != "ase":
        # a dependency of ase is missing, not ase
        raise
    raise missing_extra(
        "ase",
        "ase",
        "The ASE calculator of torchms (torchms.simulation.calculator)",
        "The native relaxation and molecular dynamics, torchms.simulation.relax "
        "and torchms.simulation.dynamics, do not need it.",
    ) from error


def structures_from_atoms(
    atoms: Atoms, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32
) -> Structures:
    """Structures of one ASE Atoms.

    Atoms without periodicity are a molecule (Structures.molecule): their cell
    is not read. Otherwise the cell must have its three vectors.

    Args:
        atoms: The atoms.
        device: Device of the structures.
        dtype: Precision of the coordinates and of the cell.

    Raises:
        ValueError: If atoms periodic along some vectors do not have a cell
            of three vectors.
    """
    pbc = torch.tensor(atoms.pbc, device=device).unsqueeze(0)
    z = torch.tensor(atoms.numbers, dtype=torch.int64, device=device)

    if not atoms.pbc.any():
        lattice = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
        x = torch.tensor(atoms.positions, dtype=dtype, device=device)
    else:
        if atoms.cell.rank < 3:
            raise ValueError("periodic atoms need a cell of three lattice vectors")
        lattice = torch.tensor(np.array(atoms.cell), dtype=dtype, device=device)
        lattice = lattice.unsqueeze(0)
        x = torch.tensor(
            atoms.get_scaled_positions(wrap=False), dtype=dtype, device=device
        )

    structures = Structures(lattice=lattice, x=x, z=z, pbc=pbc)
    # the constructor casts the coordinates to single precision
    return replace(structures, lattice=lattice, x=x)


def atoms_from_structures(structures: Structures) -> list[Atoms]:
    """ASE Atoms of each structure of a batch.

    A molecule has no cell: its positions are the ones in Å of its atoms.
    """
    positions = structures.positions().detach().double().cpu().numpy()
    lattice = structures.lattice.detach().double().cpu().numpy()
    z = structures.z.cpu().numpy()
    pbc = structures.pbc.cpu().numpy()
    ptr = structures.ptr.cpu().tolist()

    return [
        Atoms(
            numbers=z[start:stop],
            positions=positions[start:stop],
            cell=lattice[i] if pbc[i].any() else None,
            pbc=pbc[i],
        )
        for i, (start, stop) in enumerate(zip(ptr[:-1], ptr[1:]))
    ]


class TorchmsCalculator(Calculator):
    """ASE calculator of an EnergyEstimator.

    The stress is computed with the energy and the forces when the atoms are
    periodic along their three lattice vectors, and is not available
    otherwise.

    Args:
        estimator: Estimator of the energy and its derivatives, with its
            correction if it has one.
        dtype: Precision of the coordinates given to the estimator, the one of
            the model (single for the pretrained models).
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        estimator: EnergyEstimator,
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.estimator = estimator
        self.dtype = dtype

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: Sequence[str] = ("energy",),
        system_changes: Sequence[str] = tuple(all_changes),
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None

        structures = structures_from_atoms(
            self.atoms, self.estimator.device, self.dtype
        )
        stress = bool(self.atoms.pbc.all())
        prediction = self.estimator.forces(structures, stress=stress)

        energy = float(prediction.energy[0])
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": prediction.forces.double().cpu().numpy(),
        }
        if prediction.stress is not None:
            s = prediction.stress[0].double().cpu().numpy()
            # Voigt order of ASE: xx, yy, zz, yz, xz, xy
            self.results["stress"] = np.array(
                [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]
            )
