"""Tests of the forces and the stress, derived from the energy of the models."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from helpers.lennard_jones import Config, LennardJones, distorted, fcc, float64
from torchms.data import Structures
from torchms.graph.transforms import AddRadiusGraph
from torchms.models import (
    ALIGNN,
    CDVAE,
    GRACE,
    MACE,
    CHGNet,
    M3GNet,
    MatterSim,
    NequIP,
    OrbV3,
)
from torchms.models.estimator import EnergyEstimator
from torchms.models.estimator.forces import energy_forces_stress
from torchms.models.estimator.pretrained import PretrainedModel

ENERGY_MODELS = (CHGNet, GRACE, M3GNet, MACE, MatterSim, NequIP, OrbV3)


def zincblende(seed: int = 0) -> Structures:
    """Zincblende with a sheared cell and displaced atoms, in double precision."""
    return distorted(Structures.zincblende(), seed)


def moved(
    structures: Structures, positions: torch.Tensor, deformation: torch.Tensor
) -> Structures:
    """Structures with the atoms at positions, positions and cell deformed."""
    lattice = structures.lattice @ deformation
    x = (positions @ deformation) @ torch.linalg.inv(lattice[0])

    return replace(structures.without_graphs(), lattice=lattice, x=x)


def finite_differences(
    estimator: EnergyEstimator,
    structures: Structures,
    atoms: list[int],
    h: float = 1e-4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forces on some atoms and stress of a structure, by central differences."""
    positions = structures.positions()
    identity = torch.eye(3, dtype=torch.float64)
    volume = torch.linalg.det(structures.lattice[0]).abs()

    def energy(displacement: torch.Tensor, strain: torch.Tensor) -> torch.Tensor:
        return estimator(moved(structures, positions + displacement, identity + strain))

    zero_strain = torch.zeros(3, 3, dtype=torch.float64)
    forces = torch.zeros(len(atoms), 3, dtype=torch.float64)
    for row, atom in enumerate(atoms):
        for k in range(3):
            step = torch.zeros_like(positions)
            step[atom, k] = h
            difference = energy(step, zero_strain) - energy(-step, zero_strain)
            forces[row, k] = -difference[0] / (2 * h)

    stress = torch.zeros(3, 3, dtype=torch.float64)
    no_displacement = torch.zeros_like(positions)
    for i in range(3):
        for j in range(3):
            strain = torch.zeros(3, 3, dtype=torch.float64)
            strain[i, j] += h / 2
            strain[j, i] += h / 2
            difference = energy(no_displacement, strain) - energy(
                no_displacement, -strain
            )
            stress[i, j] = difference[0] / (2 * h) / volume

    return forces, stress


def perturbed(model: PretrainedModel) -> PretrainedModel:
    """A model in double precision, its parameters shifted at random.

    The coefficients MACE reads from its weights are zero buffers before: they
    are filled at random too, otherwise its energy would not depend on the
    positions.
    """
    torch.manual_seed(0)
    model = model.double().eval()
    for parameter in model.parameters():
        parameter.add_(0.1 * torch.randn_like(parameter))
    for buffer in model.buffers():
        if buffer.is_floating_point() and not buffer.any():
            buffer.normal_(std=0.1)

    return model


def test_lennard_jones_against_finite_differences():
    estimator = EnergyEstimator(LennardJones().double())
    structures = zincblende()

    prediction = estimator.forces(structures, stress=True)
    forces, stress = finite_differences(estimator, structures, [0, 3, 5])

    assert prediction.stress is not None
    np.testing.assert_allclose(prediction.forces[[0, 3, 5]], forces, rtol=1e-6)
    np.testing.assert_allclose(prediction.stress[0], stress, rtol=1e-6, atol=1e-9)
    assert prediction.energy.dtype == torch.float64


@pytest.mark.timeout(60)
@pytest.mark.parametrize("cls", ENERGY_MODELS)
def test_models_against_finite_differences(cls):
    with torch.no_grad():
        estimator = EnergyEstimator(perturbed(cls()))
    structures = zincblende()

    prediction = estimator.forces(structures, stress=True)
    forces, stress = finite_differences(estimator, structures, [0, 5])

    assert prediction.stress is not None
    assert prediction.forces.abs().max() > 1e-6
    scale = float(prediction.forces.abs().max())
    np.testing.assert_allclose(prediction.forces[[0, 5]], forces, atol=1e-6 * scale)
    # the truncation error of the differences is larger on the strain
    scale = float(prediction.stress.abs().max())
    np.testing.assert_allclose(prediction.stress[0], stress, atol=1e-5 * scale)
    # no net force on an isolated cell
    assert prediction.forces.sum(dim=0).abs().max() < 1e-9 * len(prediction.forces)


def test_forces_and_stress_of_a_crystal_at_equilibrium():
    estimator = EnergyEstimator(LennardJones())
    # a perfect crystal: every atom at a centre of symmetry
    prediction = estimator.forces(fcc(5.0), stress=True)

    assert prediction.stress is not None
    assert prediction.forces.abs().max() < 1e-6
    # cubic: the stress is a pressure, compressive below the minimum
    stress = prediction.stress[0]
    assert torch.allclose(stress, stress[0, 0] * torch.eye(3, dtype=stress.dtype))
    assert stress[0, 0] < 0
    stretched = estimator.forces(fcc(5.6), stress=True).stress
    assert stretched is not None and stretched[0, 0, 0] > 0


def test_forces_do_not_depend_on_translation_nor_on_the_attached_graph():
    estimator = EnergyEstimator(LennardJones().double())
    structures = zincblende()
    translated = replace(structures, x=structures.x + 0.3)

    reference = estimator.forces(structures, stress=True)
    shifted = estimator.forces(translated, stress=True)
    with_graph = estimator.forces(AddRadiusGraph(3.0)(structures), stress=True)

    for prediction in (shifted, with_graph):
        assert prediction.stress is not None and reference.stress is not None
        assert torch.allclose(prediction.energy, reference.energy)
        assert torch.allclose(prediction.forces, reference.forces)
        assert torch.allclose(prediction.stress, reference.stress)


def test_batch_gives_the_forces_of_each_structure():
    estimator = EnergyEstimator(LennardJones().double())
    parts = [zincblende(0), float64(fcc(5.2)), zincblende(1)]
    batch = Structures.collate(parts)

    prediction = estimator.forces(batch, stress=True)

    assert prediction.stress is not None
    for i, part in enumerate(parts):
        alone = estimator.forces(part, stress=True)
        atoms = slice(int(batch.ptr[i]), int(batch.ptr[i + 1]))
        assert alone.stress is not None
        assert torch.allclose(prediction.energy[i], alone.energy[0])
        assert torch.allclose(prediction.forces[atoms], alone.forces)
        assert torch.allclose(prediction.stress[i], alone.stress[0])


def test_correction_changes_the_energy_only():
    model = LennardJones().double()
    correction = np.zeros(128)
    correction[[16, 30]] = [0.5, -1.0]
    structures = zincblende()

    raw = EnergyEstimator(model).forces(structures, stress=True)
    corrected = EnergyEstimator(model, correction).forces(structures, stress=True)

    # 4 S and 4 Zn
    assert torch.allclose(corrected.energy - raw.energy, torch.tensor([-2.0]).double())
    assert torch.equal(corrected.forces, raw.forces)
    assert corrected.stress is not None and raw.stress is not None
    assert torch.equal(corrected.stress, raw.stress)


def test_forces_of_a_molecule():
    estimator = EnergyEstimator(LennardJones().double())
    molecule = float64(
        Structures.molecule([[0, 0, 0], [3.5, 0, 0], [0, 4.0, 0]], [18] * 3)
    )

    prediction = estimator.forces(molecule)

    assert prediction.stress is None
    assert prediction.forces.sum(dim=0).abs().max() < 1e-12
    with pytest.raises(ValueError, match="periodic along their three"):
        estimator.forces(molecule, stress=True)


def test_forces_under_no_grad():
    estimator = EnergyEstimator(LennardJones())
    with torch.no_grad():
        prediction = estimator.forces(fcc(5.0, element=18), stress=True)

    assert prediction.stress is not None
    assert not prediction.forces.requires_grad


def test_energy_forces_stress_of_a_function():
    structures = zincblende()

    def energy(structures: Structures) -> torch.Tensor:
        # sum of the squared distances of the atoms to the origin
        return (structures.positions() ** 2).sum().reshape(1)

    prediction = energy_forces_stress(energy, structures, stress=True)

    positions = structures.positions()
    assert prediction.stress is not None
    assert torch.allclose(prediction.forces, -2 * positions)
    volume = torch.linalg.det(structures.lattice[0]).abs()
    assert torch.allclose(prediction.stress[0], 2 * positions.T @ positions / volume)


def test_estimator_refuses_models_of_other_properties():
    assert all(cls.ENERGY for cls in ENERGY_MODELS)
    assert not ALIGNN.ENERGY and not CDVAE.ENERGY

    with pytest.raises(ValueError, match="ALIGNN does not predict the total energy"):
        EnergyEstimator(ALIGNN())


def test_estimator_builds_the_graph_of_the_configuration_of_its_model():
    model = LennardJones(Config(radius=5.0))
    structures = fcc(5.0)

    energy = EnergyEstimator(model)(structures)

    assert torch.allclose(
        energy, model(AddRadiusGraph(5.0, self_images=True)(structures))
    )
    assert not torch.allclose(
        energy, model(AddRadiusGraph(8.5, self_images=True)(structures))
    )
