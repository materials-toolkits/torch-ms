"""The ASE calculator, and the relaxation and the dynamics against the ones of ASE.

With the same forces, the deterministic algorithms give the same steps as ASE.
"""

import numpy as np
import pytest
import torch

from helpers.lennard_jones import LennardJones, distorted, fcc, float64
from torchms.data import Structures
from torchms.data.augmentation.actions import make_supercell
from torchms.models.estimator import EnergyEstimator
from torchms.simulation.dynamics import VelocityVerlet, initial_state, run
from torchms.simulation.relax import Config, Step, relax

ase = pytest.importorskip("ase")

# pylint: disable=wrong-import-position,wrong-import-order
from ase.calculators.fd import calculate_numerical_stress  # noqa: E402
from ase.filters import FrechetCellFilter  # noqa: E402
from ase.md.verlet import VelocityVerlet as AseVelocityVerlet  # noqa: E402
from ase.optimize import BFGS, FIRE  # noqa: E402
from ase.units import fs  # noqa: E402

from torchms.simulation.calculator import (  # noqa: E402
    TorchmsCalculator,
    atoms_from_structures,
    structures_from_atoms,
)


@pytest.fixture(scope="module")
def estimator():
    return EnergyEstimator(LennardJones().double())


def calculator(estimator: EnergyEstimator) -> TorchmsCalculator:
    return TorchmsCalculator(estimator, dtype=torch.float64)


# calculator


def test_conversions():
    structures = Structures.collate(
        [
            float64(Structures.zincblende()),
            float64(Structures.molecule([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]], [1, 8])),
        ]
    )

    crystal, molecule = atoms_from_structures(structures)

    assert crystal.pbc.all() and not molecule.pbc.any()
    assert molecule.cell.rank == 0
    np.testing.assert_allclose(molecule.positions, [[0, 0, 0], [1, 0.5, 0]])
    for atoms, i in ((crystal, 0), (molecule, 1)):
        back = structures_from_atoms(atoms, dtype=torch.float64)
        atoms_slice = slice(int(structures.ptr[i]), int(structures.ptr[i + 1]))
        assert torch.equal(back.z, structures.z[atoms_slice])
        assert torch.equal(back.pbc[0], structures.pbc[i])
        torch.testing.assert_close(
            back.positions(), structures.positions()[atoms_slice]
        )
    assert structures_from_atoms(crystal).x.dtype == torch.float32


def test_calculator_gives_the_estimator(estimator):
    structures = distorted(fcc(5.3), seed=0)
    (atoms,) = atoms_from_structures(structures)
    atoms.calc = calculator(estimator)

    prediction = estimator.forces(structures, stress=True)

    assert prediction.stress is not None
    assert atoms.get_potential_energy() == pytest.approx(float(prediction.energy[0]))
    np.testing.assert_allclose(atoms.get_forces(), prediction.forces, atol=1e-12)
    stress = prediction.stress[0]
    voigt = [stress[0, 0], stress[1, 1], stress[2, 2], stress[1, 2], stress[0, 2]]
    np.testing.assert_allclose(atoms.get_stress()[:5], voigt, atol=1e-12)
    # against the numerical stress of ASE
    np.testing.assert_allclose(
        atoms.get_stress(), calculate_numerical_stress(atoms), atol=1e-7
    )


def test_calculator_of_a_molecule(estimator):
    atoms = ase.Atoms(numbers=[18, 18], positions=[[0, 0, 0], [3.6, 0, 0]])
    atoms.calc = calculator(estimator)

    forces = atoms.get_forces()

    # closer than the minimum of the pair energy, 3.82 Å: they repel
    assert forces[0, 0] < 0 and np.allclose(forces.sum(0), 0)
    with pytest.raises(ase.calculators.calculator.PropertyNotImplementedError):
        atoms.get_stress()


# relaxation


def ase_relaxation(atoms, optimizer, cell: bool, fmax: float, steps: int = 500):
    """Positions and cells of each step of an optimizer of ASE."""
    frames = []
    target = FrechetCellFilter(atoms) if cell else atoms
    dynamics = optimizer(target, logfile=None)
    dynamics.attach(
        lambda: frames.append((atoms.get_positions(), np.array(atoms.cell)))
    )
    dynamics.run(fmax=fmax, steps=steps)
    return frames, dynamics.nsteps


@pytest.mark.timeout(60)
@pytest.mark.parametrize("cell", [False, True], ids=["positions", "cell"])
def test_fire_takes_the_steps_of_ase(estimator, cell):
    structures = distorted(fcc(5.6), seed=0)
    (atoms,) = atoms_from_structures(structures)
    atoms.calc = calculator(estimator)

    expected, steps = ase_relaxation(atoms, FIRE, cell, fmax=0.01)
    frames: list[Step] = []
    relaxation = relax(
        estimator,
        structures,
        Config(fmax=0.01, cell=cell),
        observer=frames.append,
    )

    assert int(relaxation.steps[0]) == steps
    assert len(frames) == len(expected)
    for frame, (positions, lattice) in zip(frames, expected):
        positions_here = frame.structures.positions().numpy()
        # the cell is the exponential of a matrix: scipy's and torch's differ
        np.testing.assert_allclose(positions_here, positions, atol=1e-8)
        np.testing.assert_allclose(frame.structures.lattice[0], lattice, atol=1e-8)


@pytest.mark.timeout(60)
def test_bfgs_of_ase_finds_the_same_minimum(estimator):
    structures = distorted(fcc(5.6), seed=0)
    (atoms,) = atoms_from_structures(structures)
    atoms.calc = calculator(estimator)

    ase_relaxation(atoms, BFGS, cell=True, fmax=1e-5, steps=2000)
    relaxation = relax(estimator, structures, Config(fmax=1e-5, max_steps=2000))

    assert relaxation.converged.all()
    assert atoms.get_potential_energy() == pytest.approx(
        float(relaxation.prediction.energy[0]), abs=1e-9
    )
    np.testing.assert_allclose(
        atoms.cell.cellpar(),
        atoms_from_structures(relaxation.structures)[0].cell.cellpar(),
        # the energy is flat near the minimum: they stop at different points
        atol=1e-3,
    )


# dynamics


@pytest.mark.timeout(60)
def test_velocity_verlet_takes_the_steps_of_ase(estimator):
    structures = float64(make_supercell(fcc(5.27), torch.tensor([[2, 2, 2]])))
    generator = torch.Generator().manual_seed(0)
    state = initial_state(estimator, structures, 40.0, generator)
    (atoms,) = atoms_from_structures(structures)
    atoms.calc = calculator(estimator)
    atoms.set_array("masses", state.masses.numpy())
    # velocities in Å/fs, momenta of ASE in u Å per its unit of time
    atoms.set_velocities(state.velocities.numpy() / fs)

    AseVelocityVerlet(atoms, timestep=2.0 * fs, logfile=None).run(100)
    state = run(estimator, state, VelocityVerlet(timestep=2.0), 100)

    np.testing.assert_allclose(state.positions, atoms.get_positions(), atol=1e-9)
    np.testing.assert_allclose(
        state.velocities, atoms.get_velocities() * fs, atol=1e-10
    )
    # the units of ASE are of CODATA 2014, the ones of torchms of 2018: the
    # atomic mass unit differs by 2e-9
    assert atoms.get_kinetic_energy() == pytest.approx(
        float(state.kinetic_energy()[0]), rel=1e-8
    )
