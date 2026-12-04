"""Tests of the molecular dynamics, with a Lennard-Jones potential."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from helpers.lennard_jones import LennardJones, fcc, float64
from torchms.data import Structures
from torchms.data.augmentation.actions import make_supercell
from torchms.graph.graph import Graph
from torchms.models.estimator import EnergyEstimator
from torchms.simulation.dynamics import (
    Bussi,
    Langevin,
    Recorder,
    StochasticCellRescaling,
    VelocityVerlet,
    atomic_masses,
    initial_state,
    linear_ramp,
    maxwell_boltzmann,
    run,
)
from torchms.simulation.units import BOLTZMANN, GPA


@pytest.fixture(scope="module")
def estimator():
    return EnergyEstimator(LennardJones().double())


def argon(copies: int = 1, a: float = 5.27) -> Structures:
    """Copies of a supercell 2x2x2 of fcc argon, 32 atoms, near the minimum."""
    cell = float64(make_supercell(fcc(a), torch.tensor([[2, 2, 2]])))
    return Structures.collate([cell] * copies)


def momentum(structures: Structures, velocities: torch.Tensor) -> torch.Tensor:
    masses = atomic_masses(structures.z)
    graph = Graph.without_edges(structures.num_atoms)
    return graph.aggregate_nodes_to_structures(masses[:, None] * velocities)


def test_maxwell_boltzmann():
    structures = argon(3)
    temperature = torch.tensor([10.0, 100.0, 300.0], dtype=torch.float64)
    generator = torch.Generator().manual_seed(0)
    masses = atomic_masses(structures.z)

    velocities = maxwell_boltzmann(structures, masses, temperature, generator)

    assert momentum(structures, velocities).abs().max() < 1e-10
    state = initial_state(
        EnergyEstimator(LennardJones().double()), structures, velocities=velocities
    )
    assert torch.allclose(state.temperature(), temperature)

    again = maxwell_boltzmann(
        structures, masses, temperature, torch.Generator().manual_seed(0)
    )
    assert torch.equal(velocities, again)


def test_initial_state_at_rest(estimator):
    state = initial_state(estimator, argon())

    assert state.velocities.abs().max() == 0
    assert state.temperature()[0] == 0
    # a perfect crystal: no force
    assert state.prediction.forces.abs().max() < 1e-10
    assert torch.isnan(state.pressure()).all()


@pytest.mark.timeout(60)
def test_velocity_verlet_conserves_the_energy(estimator):
    generator = torch.Generator().manual_seed(0)
    state = initial_state(estimator, argon(2), temperature=40.0, generator=generator)
    integrator = VelocityVerlet(timestep=2.0)
    recorder = Recorder()

    state = run(estimator, state, integrator, 300, [recorder], interval=10)

    observables = recorder.observables()
    assert observables.step.tolist() == list(range(0, 301, 10))
    assert observables.time[-1] == 600.0
    drift = (observables.conserved - observables.conserved[0]).abs().max()
    # 1e-4 of the kinetic energy at 40 K of 32 atoms, 0.16 eV
    assert drift < 1e-4 * float(observables.kinetic_energy[0].max())
    # equipartition: half of the kinetic energy goes to the potential energy
    assert 10 < observables.temperature[-10:].mean() < 30
    assert momentum(state.structures, state.velocities).abs().max() < 1e-10


@pytest.mark.timeout(60)
def test_dynamics_of_a_batch_is_the_one_of_each_structure(estimator):
    structures = Structures.collate([argon(), argon(a=5.4)])
    generator = torch.Generator().manual_seed(0)
    state = initial_state(estimator, structures, temperature=30.0, generator=generator)

    batch = run(estimator, state, VelocityVerlet(timestep=2.0), 50)

    for i in range(2):
        atoms = slice(32 * i, 32 * i + 32)
        alone = initial_state(
            estimator,
            argon(a=[5.27, 5.4][i]),
            velocities=state.velocities[atoms],
        )
        alone = run(estimator, alone, VelocityVerlet(timestep=2.0), 50)
        assert torch.allclose(batch.positions[atoms], alone.positions)
        assert torch.allclose(batch.velocities[atoms], alone.velocities)


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "integrator",
    [
        Langevin(temperature=0.0, timestep=2.0, friction=0.05),
        Bussi(temperature=0.0, timestep=2.0, tau=50.0),
    ],
    ids=["langevin", "bussi"],
)
def test_thermostats_hold_the_temperature_of_each_structure(estimator, integrator):
    # four structures at each of three temperatures
    temperature = torch.tensor([20.0, 50.0, 80.0], dtype=torch.float64).repeat(4)
    integrator = replace(integrator, temperature=temperature)
    generator = torch.Generator().manual_seed(0)
    structures = argon(12)
    state = initial_state(estimator, structures, temperature, generator)
    recorder = Recorder()

    state = run(
        estimator, state, integrator, 1000, [recorder], interval=10, generator=generator
    )

    observables = recorder.observables()
    # second half, averaged over the four structures of each temperature
    mean = observables.temperature[50:].mean(0).reshape(4, 3).mean(0)
    torch.testing.assert_close(mean, temperature[:3], rtol=0.05, atol=0)
    # canonical fluctuations of the kinetic energy: var(T)/T² = 2 / dof
    relative = observables.temperature[50:].std(0) / observables.temperature[50:].mean(
        0
    )
    assert 0.5 * math.sqrt(2 / 93) < relative.mean() < 1.5 * math.sqrt(2 / 93)
    # the conserved quantity drifts much less than the work of the thermostat
    conserved = observables.conserved - observables.conserved[0]
    work = observables.kinetic_energy.abs().max()
    assert conserved.abs().max() < 1e-2 * work
    assert momentum(state.structures, state.velocities).abs().max() < 1e-9


@pytest.mark.timeout(60)
def test_temperature_follows_a_ramp(estimator):
    generator = torch.Generator().manual_seed(1)
    ramp = linear_ramp(20.0, 80.0, steps=400)
    state = initial_state(estimator, argon(8), temperature=20.0, generator=generator)
    recorder = Recorder()

    run(
        estimator,
        state,
        Langevin(temperature=ramp, timestep=2.0, friction=0.05),
        600,
        [recorder],
        interval=50,
        generator=generator,
    )

    temperature = recorder.observables().temperature.mean(1)
    assert temperature[-1] > 65 and temperature[0] < 25
    # rises with the ramp, then stays
    assert (temperature[2:9].diff() > -5).all()
    assert abs(temperature[-3:].mean() - 80) < 8


@pytest.mark.timeout(120)
def test_barostat_holds_the_pressure(estimator):
    generator = torch.Generator().manual_seed(0)
    pressure = torch.tensor([0.0, 0.3], dtype=torch.float64).repeat(4)
    structures = argon(8)
    state = initial_state(
        estimator, structures, temperature=40.0, generator=generator, stress=True
    )
    integrator = StochasticCellRescaling(
        temperature=40.0,
        pressure=pressure,
        timestep=2.0,
        tau_p=300.0,
        compressibility=0.5,
    )
    recorder = Recorder()

    state = run(
        estimator, state, integrator, 1500, [recorder], interval=10, generator=generator
    )

    observables = recorder.observables()
    mean_pressure = observables.pressure[60:].mean(0).reshape(4, 2).mean(0)
    torch.testing.assert_close(mean_pressure, pressure[:2], rtol=0, atol=0.03)
    volume = observables.volume[60:].mean(0).reshape(4, 2).mean(0)
    assert volume[1] < volume[0]
    temperature = observables.temperature[60:].mean()
    assert abs(temperature - 40) < 3
    # the shape of the cells does not change
    lattice = state.lattice / torch.linalg.det(state.lattice)[:, None, None] ** (1 / 3)
    assert torch.allclose(lattice, lattice[0].expand_as(lattice))


def scaled(structures: Structures, a: torch.Tensor) -> Structures:
    """Each cell of fcc argon with its lattice constant a."""
    return replace(structures, lattice=structures.lattice * (a / 5.27)[:, None, None])


def nvt_pressure(estimator, a: torch.Tensor, steps: int) -> torch.Tensor:
    """Mean pressure in GPa of argon at 60 K at each lattice constant, NVT."""
    generator = torch.Generator().manual_seed(1)
    state = initial_state(estimator, scaled(argon(len(a)), a), 60.0, generator)
    recorder = Recorder()
    run(
        estimator,
        state,
        Bussi(temperature=60.0, timestep=2.0, stress=True),
        steps,
        [recorder],
        interval=10,
        generator=generator,
    )
    observables = recorder.observables()
    return observables.pressure[observables.step >= steps // 3].mean(0)


@pytest.mark.parametrize(
    "integrator",
    [
        VelocityVerlet(timestep=2.0, stress=True),
        Langevin(temperature=40.0, timestep=2.0, stress=True),
        Bussi(temperature=40.0, timestep=2.0, stress=True),
    ],
)
def test_pressure_at_constant_volume(estimator, integrator):
    generator = torch.Generator().manual_seed(0)
    state = initial_state(estimator, argon(2), 40.0, generator)
    volume = state.volume()

    state = run(estimator, state, integrator, 5, generator=generator)

    assert torch.isfinite(state.pressure()).all()
    assert torch.equal(state.volume(), volume)
    # without the option, no stress
    assert run(estimator, state, Bussi(temperature=40.0), 1).pressure().isnan().all()


@pytest.mark.full
@pytest.mark.timeout(900)
def test_barostat_samples_the_npt_volume(estimator):
    # the mean volume of the exact NPT ensemble, p(V) ∝ exp(-(F(V) + P V)/kT),
    # from the pressure P(V) = -dF/dV of NVT runs at fixed volumes: in a cell
    # of 32 atoms the volume fluctuates by 2% and P(V) is curved, so it is not
    # the volume of zero pressure
    lattice_constants = torch.linspace(5.27, 5.59, 9, dtype=torch.float64)
    pressure = nvt_pressure(estimator, lattice_constants.repeat_interleave(4), 6000)
    volumes = lattice_constants**3 / 4  # Å³ per atom
    cubic = np.polyfit(volumes, pressure.reshape(9, 4).mean(1), 3)
    grid = np.linspace(volumes[0], volumes[-1], 4001)
    work = np.polyval(cubic, grid) * GPA * 32  # P dV of the cell, per Å³/atom
    free_energy = -np.concatenate(
        [[0.0], np.cumsum((work[1:] + work[:-1]) / 2 * np.diff(grid))]
    )
    weight = np.exp(-(free_energy - free_energy.min()) / (BOLTZMANN * 60.0))
    assert weight[[0, -1]].max() < 0.01 * weight.max()  # the grid holds p(V)
    expected = (grid * weight).sum() / weight.sum()

    generator = torch.Generator().manual_seed(2)
    structures = scaled(argon(32), torch.full((32,), 5.43, dtype=torch.float64))
    state = initial_state(estimator, structures, 60.0, generator, stress=True)
    recorder = Recorder()
    run(
        estimator,
        state,
        StochasticCellRescaling(
            temperature=60.0, timestep=2.0, tau_p=300.0, compressibility=0.5
        ),
        10000,
        [recorder],
        interval=10,
        generator=generator,
    )

    observables = recorder.observables()
    volume = observables.volume[observables.step >= 2500].mean() / 32
    # statistical error of the mean about 0.07%
    assert abs(volume / expected - 1) < 2.5e-3


def test_barostat_needs_periodic_structures(estimator):
    molecule = float64(
        Structures.molecule([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0]], [18, 18])
    )
    state = initial_state(estimator, molecule)

    with pytest.raises(ValueError, match="periodic along their three"):
        StochasticCellRescaling(temperature=10.0).step(estimator, state)


def test_seed_gives_the_same_trajectory(estimator):
    def trajectory() -> torch.Tensor:
        generator = torch.Generator().manual_seed(3)
        state = initial_state(estimator, argon(2), 30.0, generator)
        state = run(
            estimator, state, Langevin(temperature=30.0), 20, generator=generator
        )
        return state.positions

    assert torch.equal(trajectory(), trajectory())


def test_recorder_keeps_frames(estimator):
    state = initial_state(estimator, argon(2), 30.0, torch.Generator().manual_seed(0))
    recorder = Recorder(frames=True)

    run(estimator, state, VelocityVerlet(), 10, [recorder], interval=5)

    assert recorder.frames is not None and len(recorder.frames) == 3
    frame = recorder.frames[-1]
    assert frame.device() == torch.device("cpu") and frame.graph is None
    assert torch.allclose(
        frame.total_energy.double(),
        recorder.records[-1].potential_energy,
        rtol=1e-6,
    )
    assert ((frame.x >= 0) & (frame.x < 1)).all()
