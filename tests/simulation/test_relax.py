"""Tests of the relaxation at 0 K, with a Lennard-Jones potential."""

import numpy as np
import pytest
import torch

from helpers.lennard_jones import LennardJones, distorted, fcc, float64
from torchms.data import Structures
from torchms.graph.geometry import lattice_parameters
from torchms.models.estimator import EnergyEstimator
from torchms.simulation.relax import Config, Step, relax
from torchms.simulation.units import GPA


@pytest.fixture(scope="module")
def estimator():
    return EnergyEstimator(LennardJones().double())


def minimum_lattice_constant(estimator: EnergyEstimator) -> float:
    """Lattice constant of the cubic cell of lowest energy, by a parabola."""
    constants = np.linspace(5.24, 5.30, 7)
    energies = [float(estimator(fcc(a))[0]) for a in constants]
    c2, c1, _ = np.polyfit(constants, energies, 2)

    return -c1 / (2 * c2)


@pytest.mark.timeout(60)
def test_relaxed_fcc_is_cubic_at_the_minimum(estimator):
    structures = distorted(fcc(5.6), seed=0)

    relaxation = relax(estimator, structures, Config(fmax=1e-5, max_steps=2000))

    assert relaxation.converged.all()
    lengths, angles = lattice_parameters(relaxation.structures.lattice)
    expected = minimum_lattice_constant(estimator)
    np.testing.assert_allclose(lengths[0], expected, atol=2e-3)
    np.testing.assert_allclose(angles[0], 90.0, atol=1e-2)

    stress = relaxation.prediction.stress
    assert stress is not None and stress.abs().max() < 1e-5
    assert relaxation.prediction.forces.abs().max() < 1e-5
    # stored in single precision, as every property of Structures
    assert torch.allclose(
        relaxation.structures.total_energy.double(), relaxation.prediction.energy
    )
    # wrapped in the cell
    assert (relaxation.structures.x >= 0).all() and (relaxation.structures.x < 1).all()


def test_positions_only_keep_the_cell(estimator):
    structures = distorted(fcc(5.3), seed=1)

    relaxation = relax(estimator, structures, Config(fmax=1e-4, cell=False))

    assert relaxation.converged.all()
    assert relaxation.prediction.stress is None
    assert torch.allclose(relaxation.structures.lattice, structures.lattice)
    assert relaxation.prediction.forces.norm(dim=-1).max() < 1e-4
    assert relaxation.prediction.energy < estimator(structures)


@pytest.mark.timeout(60)
def test_batch_relaxes_each_structure_as_alone(estimator):
    parts = [distorted(fcc(5.6), 0), distorted(fcc(5.0), 1), distorted(fcc(5.3), 2)]
    config = Config(fmax=1e-3)

    batch = relax(estimator, Structures.collate(parts), config)

    assert batch.converged.all()
    # the structures do not converge at the same step
    assert len(batch.steps.unique()) == 3
    for i, part in enumerate(parts):
        alone = relax(estimator, part, config)
        atoms = slice(4 * i, 4 * i + 4)
        assert int(batch.steps[i]) == int(alone.steps[0])
        assert torch.allclose(batch.structures.lattice[i], alone.structures.lattice[0])
        assert torch.allclose(batch.structures.x[atoms], alone.structures.x)
        assert torch.allclose(batch.prediction.energy[i], alone.prediction.energy[0])


def test_structures_which_do_not_converge_stop(estimator):
    structures = Structures.collate([distorted(fcc(5.6), 0), fcc(5.0)])

    relaxation = relax(estimator, structures, Config(fmax=1e-6, max_steps=3))

    assert not relaxation.converged.any()
    assert relaxation.steps.tolist() == [3, 3]


def test_observer_sees_the_structures_still_relaxing(estimator):
    structures = Structures.collate([distorted(fcc(5.6), 0), fcc(5.27)])
    steps: list[Step] = []

    relax(estimator, structures, Config(fmax=1e-2), observer=steps.append)

    # the perfect crystal near the minimum converges first, the other one goes on
    assert steps[0].index.tolist() == [0, 1]
    assert steps[-1].index.tolist() == [0]
    assert [step.step for step in steps] == list(range(len(steps)))
    assert (steps[-1].fmax < 1e-2).all() and (steps[0].fmax >= 0).all()


@pytest.mark.timeout(60)
def test_pressure_compresses_the_cell(estimator):
    structures = distorted(fcc(5.3), seed=0)
    pressure = 0.5

    free = relax(estimator, structures, Config(fmax=1e-5, max_steps=2000))
    compressed = relax(
        estimator, structures, Config(fmax=1e-5, max_steps=2000, pressure=pressure)
    )

    assert compressed.converged.all()
    volume = torch.linalg.det(compressed.structures.lattice).abs()
    assert volume < torch.linalg.det(free.structures.lattice).abs()
    # the stress balances the pressure
    stress = compressed.prediction.stress
    assert stress is not None
    identity = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(stress[0], -pressure * GPA * identity, atol=1e-5)


def test_hydrostatic_relaxation_keeps_the_shape(estimator):
    structures = distorted(fcc(5.5), seed=3)

    relaxation = relax(estimator, structures, Config(fmax=1e-4, hydrostatic=True))

    lengths, angles = lattice_parameters(structures.lattice)
    relaxed_lengths, relaxed_angles = lattice_parameters(relaxation.structures.lattice)
    assert torch.allclose(relaxed_angles, angles, atol=1e-6)
    ratio = relaxed_lengths / lengths
    assert torch.allclose(ratio, ratio[0, 0].expand_as(ratio))
    assert not torch.allclose(ratio, torch.ones_like(ratio))


def test_constant_volume_relaxation(estimator):
    structures = distorted(fcc(5.5), seed=3)

    relaxation = relax(estimator, structures, Config(fmax=1e-3, constant_volume=True))

    volume = torch.linalg.det(structures.lattice).abs()
    relaxed = torch.linalg.det(relaxation.structures.lattice).abs()
    # only conserved to first order, as by ASE
    assert torch.allclose(relaxed, volume, rtol=1e-3)


def test_molecule(estimator):
    # three atoms of argon relax to an equilateral triangle at the minimum of
    # the pair energy, 2^(1/6) sigma (shifted at the radius: the same minimum)
    molecule = float64(
        Structures.molecule(
            [[0.0, 0.0, 0.0], [3.6, 0.0, 0.0], [1.5, 3.0, 0.0]], [18] * 3
        )
    )

    with pytest.raises(ValueError, match="periodic along their three"):
        relax(estimator, molecule)

    relaxation = relax(estimator, molecule, Config(fmax=1e-6, cell=False))

    positions = relaxation.structures.positions()
    distances = torch.pdist(positions)
    np.testing.assert_allclose(distances, 2 ** (1 / 6) * 3.4, rtol=1e-5)
    assert torch.equal(relaxation.structures.lattice, molecule.lattice)
