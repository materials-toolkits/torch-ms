"""Molecular dynamics of batches of structures: NVE, NVT and NPT.

Every structure of a batch has its own atoms, velocities, temperature and
pressure; the forces of the whole batch are computed at once. The positions
and the velocities are kept in double precision; the structures given to the
estimator are in the precision of the structures given, their atoms wrapped
in the cell.

* VelocityVerlet: constant energy (NVE).
* Langevin: constant temperature (NVT), BAOAB splitting (Leimkuhler and
  Matthews, Appl. Math. Res. Express 2013, 34).
* Bussi: constant temperature (NVT), stochastic velocity rescaling (Bussi,
  Donadio and Parrinello, J. Chem. Phys. 126, 014101, 2007), as ASE's Bussi.
* StochasticCellRescaling: constant temperature and pressure (NPT), the
  thermostat of Bussi and an isotropic barostat (Bernetti and Bussi,
  J. Chem. Phys. 153, 114107, 2020).

A temperature is a float in K, a tensor with one temperature per structure,
or a schedule, a function of the step giving them (linear_ramp).

```python
estimator = EnergyEstimator(OrbV3.from_pretrained(device="cuda"))
generator = torch.Generator("cuda").manual_seed(0)
state = initial_state(estimator, structures, temperature=300.0, generator=generator)
recorder = Recorder()
state = run(
    estimator, state, Bussi(temperature=300.0), steps=10_000,
    observers=[recorder], interval=10, generator=generator,
)
temperatures = recorder.observables().temperature  # (n_records, n_struct)
```
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import Callable, Protocol, Sequence

import torch
from jaxtyping import Float

from torchms.data.batching import Structures
from torchms.data.constants import get_element
from torchms.graph.geometry import cartesian
from torchms.graph.graph import Graph
from torchms.models.estimator.energy import EnergyEstimator
from torchms.models.estimator.forces import Prediction
from torchms.simulation.units import BOLTZMANN, GPA, KINETIC

Temperature = float | torch.Tensor | Callable[[int], torch.Tensor]

# atomic numbers with a mass in torchms.data.constants
MAX_ATOMIC_NUMBER = 118


def atomic_masses(z: torch.Tensor) -> Float[torch.Tensor, "n_atoms"]:
    """Mass of each atom in u, from its atomic number, in double precision.

    Examples:
        >>> atomic_masses(torch.tensor([1, 6, 18]))
        tensor([ 1.0080, 12.0110, 39.9480], dtype=torch.float64)
    """
    table = torch.tensor(
        [0.0] + [get_element(i).mass for i in range(1, MAX_ATOMIC_NUMBER + 1)],
        dtype=torch.float64,
        device=z.device,
    )
    return table[z]


def linear_ramp(
    start: float | torch.Tensor, stop: float | torch.Tensor, steps: int
) -> Callable[[int], torch.Tensor]:
    """Temperature going linearly from start to stop in a number of steps, then stop.

    Examples:
        >>> ramp = linear_ramp(300.0, 600.0, steps=100)
        >>> ramp(0), ramp(50), ramp(1000)
        (tensor(300., dtype=torch.float64), tensor(450., dtype=torch.float64), \
tensor(600., dtype=torch.float64))
    """
    start = torch.as_tensor(start, dtype=torch.float64)
    stop = torch.as_tensor(stop, dtype=torch.float64)

    def temperature(step: int) -> torch.Tensor:
        fraction = min(step / steps, 1.0) if steps > 0 else 1.0
        return start + (stop - start) * fraction

    return temperature


def target_temperature(
    temperature: Temperature, step: int, n_struct: int, device: torch.device
) -> Float[torch.Tensor, "n_struct"]:
    """Temperature of each structure at a step, in K, in double precision."""
    if callable(temperature):
        temperature = temperature(step)

    # a float, or a scalar of a schedule built on the CPU, is created on the device
    values = torch.as_tensor(temperature, dtype=torch.float64, device=device)
    return values.expand(n_struct)


@dataclass(frozen=True)
class MDState:
    """State of the dynamics of a batch of structures.

    Attributes:
        structures: Structures at the current positions, given to the
            estimator: their atomic numbers, batch and periodicity.
        positions: Positions of the atoms in Å, not wrapped in the cell,
            shape (n_atoms, 3), double precision.
        lattice: Cells in Å, shape (n_struct, 3, 3), double precision.
        velocities: Velocities in Å/fs, shape (n_atoms, 3), double precision.
        masses: Masses in u, shape (n_atoms,).
        prediction: Energy, forces and stress at the current positions.
        step: Number of steps done.
        time: Time in fs.
        work: Energy given to each structure by the thermostat in eV, shape
            (n_struct,): the total energy minus it is conserved.
    """

    structures: Structures
    positions: Float[torch.Tensor, "n_atoms 3"]
    lattice: Float[torch.Tensor, "n_struct 3 3"]
    velocities: Float[torch.Tensor, "n_atoms 3"]
    masses: Float[torch.Tensor, "n_atoms"]
    prediction: Prediction
    step: int = 0
    time: float = 0.0
    work: Float[torch.Tensor, "n_struct"] | None = None

    def graph(self) -> Graph:
        """Graph without edges of the atoms, to sum over each structure."""
        return Graph.without_edges(self.structures.num_atoms)

    def degrees_of_freedom(self) -> Float[torch.Tensor, "n_struct"]:
        """3N - 3 for each structure: the centre of mass does not move."""
        return (3 * self.structures.num_atoms - 3).double()

    def kinetic_energy(self) -> Float[torch.Tensor, "n_struct"]:
        """Kinetic energy of each structure in eV."""
        per_atom = 0.5 * KINETIC * self.masses * (self.velocities**2).sum(-1)
        return self.graph().aggregate_nodes_to_structures(per_atom)

    def temperature(self) -> Float[torch.Tensor, "n_struct"]:
        """Temperature of each structure in K, 0 for a single atom."""
        dof = self.degrees_of_freedom()
        return 2 * self.kinetic_energy() / (dof.clamp(min=1) * BOLTZMANN)

    def volume(self) -> Float[torch.Tensor, "n_struct"]:
        """Volume of each cell in Å³."""
        return torch.linalg.det(self.lattice).abs()  # pylint: disable=not-callable

    def pressure(self) -> Float[torch.Tensor, "n_struct"]:
        """Pressure of each structure in GPa, from the stress and the
        velocities; NaN without stress."""
        if self.prediction.stress is None:
            return torch.full_like(self.volume(), math.nan)

        stress = self.prediction.stress.double()
        virial = -torch.diagonal(stress, dim1=1, dim2=2).sum(-1) / 3
        kinetic = 2 * self.kinetic_energy() / (3 * self.volume())
        return (virial + kinetic) / GPA

    def accelerations(self) -> Float[torch.Tensor, "n_atoms 3"]:
        """Acceleration of each atom in Å/fs²."""
        return self.prediction.forces.double() / (KINETIC * self.masses[:, None])


def _evaluate(
    estimator: EnergyEstimator,
    state: MDState,
    positions: torch.Tensor,
    lattice: torch.Tensor,
    stress: bool,
) -> MDState:
    """State with new positions and cell, and their energy, forces and stress."""
    structures = state.structures
    # pylint: disable-next=not-callable
    x = cartesian(positions, torch.linalg.inv(lattice), structures.batch)
    # wrapped, so that coordinates far from the cell keep their precision
    x = torch.where(structures.pbc[structures.batch], x - x.floor(), x)

    dtype = structures.x.dtype
    structures = replace(structures, x=x.to(dtype), lattice=lattice.to(dtype))
    prediction = estimator.forces(structures, stress=stress)

    return replace(
        state,
        structures=structures,
        positions=positions,
        lattice=lattice,
        prediction=prediction,
    )


def initial_state(
    estimator: EnergyEstimator,
    structures: Structures,
    temperature: Temperature | None = None,
    generator: torch.Generator | None = None,
    *,
    masses: torch.Tensor | None = None,
    velocities: torch.Tensor | None = None,
    stress: bool = False,
) -> MDState:
    """State at the start of the dynamics, with the forces of the estimator.

    Args:
        estimator: Estimator of the forces.
        structures: Structures, on the device of the estimator.
        temperature: Temperature of the initial velocities, drawn from the
            distribution of Maxwell and Boltzmann, see maxwell_boltzmann. The
            atoms are at rest if None.
        generator: Random generator on the device of the structures, the
            global one if None.
        masses: Masses of the atoms in u, the ones of their elements by default.
        velocities: Initial velocities in Å/fs, instead of temperature.
        stress: Whether to compute the stress, which the barostat needs: it
            is computed at the first step otherwise.
    """
    structures = structures.without_graphs()
    if masses is None:
        masses = atomic_masses(structures.z)
    masses = masses.double()

    if velocities is None:
        if temperature is None:
            velocities = torch.zeros_like(structures.x, dtype=torch.float64)
        else:
            velocities = maxwell_boltzmann(structures, masses, temperature, generator)

    state = MDState(
        structures=structures,
        positions=structures.positions().double(),
        lattice=structures.lattice.double(),
        velocities=velocities.double(),
        masses=masses,
        # replaced by the one of the estimator below
        prediction=Prediction(
            torch.zeros_like(masses[: len(structures)]), velocities, None
        ),
        work=torch.zeros(len(structures), dtype=torch.float64, device=masses.device),
    )
    return _evaluate(estimator, state, state.positions, state.lattice, stress)


def maxwell_boltzmann(
    structures: Structures,
    masses: torch.Tensor,
    temperature: Temperature,
    generator: torch.Generator | None = None,
    exact: bool = True,
) -> Float[torch.Tensor, "n_atoms 3"]:
    """Velocities drawn at a temperature, without motion of the centre of mass.

    Args:
        structures: Structures of the atoms.
        masses: Masses of the atoms in u.
        temperature: Temperature in K, of each structure or of all, see
            target_temperature (a schedule is read at step 0).
        generator: Random generator on the device of the structures.
        exact: Rescale the velocities of each structure to have exactly the
            temperature.

    Returns:
        Velocities in Å/fs, double precision.
    """
    device = masses.device
    graph = Graph.without_edges(structures.num_atoms)
    target = target_temperature(temperature, 0, len(structures), device)

    noise = torch.randn(
        len(masses), 3, generator=generator, dtype=torch.float64, device=device
    )
    scale = (BOLTZMANN * graph.unpool_structures(target) / (KINETIC * masses)).sqrt()
    velocities = _without_drift(graph, masses, noise * scale[:, None])

    if exact:
        state_kinetic = graph.aggregate_nodes_to_structures(
            0.5 * KINETIC * masses * (velocities**2).sum(-1)
        )
        dof = (3 * structures.num_atoms - 3).double()
        current = 2 * state_kinetic / (dof.clamp(min=1) * BOLTZMANN)
        factor = torch.where(current > 0, (target / current).sqrt(), 0.0)
        velocities = velocities * graph.unpool_structures(factor)[:, None]

    return velocities


def _without_drift(
    graph: Graph, masses: torch.Tensor, velocities: torch.Tensor
) -> torch.Tensor:
    """Velocities minus the one of the centre of mass of their structure."""
    momentum = graph.aggregate_nodes_to_structures(masses[:, None] * velocities)
    total_mass = graph.aggregate_nodes_to_structures(masses)
    drift = momentum / total_mass[:, None]

    return velocities - graph.unpool_structures(drift)


def _bussi_factor(
    state: MDState,
    target: torch.Tensor,
    dt: float,
    tau: float,
    generator: torch.Generator | None,
) -> Float[torch.Tensor, "n_struct"]:
    """Factor of the velocities of the thermostat of Bussi, equation (A7)."""
    device = target.device
    kinetic = state.kinetic_energy()
    dof = state.degrees_of_freedom()
    target_kinetic = 0.5 * dof * BOLTZMANN * target
    decay = math.exp(-dt / tau)

    normal = torch.randn(
        len(target), generator=generator, dtype=torch.float64, device=device
    )
    # a sum of dof - 1 squared normal numbers for each structure
    counts = (dof - 1).clamp(min=0).long()
    squares = torch.randn(
        int(counts.sum()), generator=generator, dtype=torch.float64, device=device
    )
    sums = Graph.without_edges(counts).aggregate_nodes_to_structures(squares**2)

    scaling = (1 - decay) * target_kinetic / (kinetic.clamp(min=1e-300) * dof.clamp(1))
    alpha_squared = (
        decay + scaling * (sums + normal**2) + 2 * normal * (decay * scaling).sqrt()
    )
    # nothing to rescale without kinetic energy nor degree of freedom
    return torch.where((kinetic > 0) & (dof > 0), alpha_squared.sqrt(), 1.0)


class Integrator(Protocol):
    """A step of molecular dynamics."""

    def step(
        self,
        estimator: EnergyEstimator,
        state: MDState,
        generator: torch.Generator | None,
    ) -> MDState:
        """The state one step later."""
        ...  # pylint: disable=unnecessary-ellipsis

    def conserved(self, state: MDState) -> Float[torch.Tensor, "n_struct"]:
        """Quantity conserved by the exact dynamics, to measure the drift."""
        ...  # pylint: disable=unnecessary-ellipsis


def _verlet(
    estimator: EnergyEstimator,
    state: MDState,
    dt: float,
    stress: bool,
    barostat: Callable[[MDState], MDState] | None = None,
) -> MDState:
    """A step of velocity Verlet; the barostat rescales the state before the forces."""
    velocities = state.velocities + 0.5 * dt * state.accelerations()
    positions = state.positions + dt * velocities
    state = replace(state, positions=positions, velocities=velocities)
    if barostat is not None:
        state = barostat(state)

    state = _evaluate(estimator, state, state.positions, state.lattice, stress)
    velocities = state.velocities + 0.5 * dt * state.accelerations()

    return replace(
        state, velocities=velocities, step=state.step + 1, time=state.time + dt
    )


@dataclass(frozen=True)
class VelocityVerlet:
    """Constant number of atoms, volume and energy (NVE), as ASE's VelocityVerlet.

    Args:
        timestep: Time step in fs.
        stress: Whether to compute the stress at each step, for the pressure
            of the observables (an equation of state); it costs a little
            more. The volume does not change.
    """

    timestep: float = 1.0
    stress: bool = False

    def step(
        self,
        estimator: EnergyEstimator,
        state: MDState,
        generator: torch.Generator | None = None,
    ) -> MDState:
        """The state one step later, deterministic."""
        del generator
        return _verlet(estimator, state, self.timestep, self.stress)

    def conserved(self, state: MDState) -> Float[torch.Tensor, "n_struct"]:
        """Total energy of each structure in eV."""
        return state.prediction.energy.double() + state.kinetic_energy()


@dataclass(frozen=True)
class Langevin:
    """Constant temperature (NVT), Langevin dynamics with the BAOAB splitting.

    The random forces of a structure do not move its centre of mass.

    Args:
        temperature: Temperature in K, see target_temperature.
        timestep: Time step in fs.
        friction: Friction in 1/fs: the velocities forget themselves in
            1/friction fs.
        stress: Whether to compute the stress at each step, for the pressure
            of the observables (an equation of state); it costs a little
            more. The volume does not change.
    """

    temperature: Temperature
    timestep: float = 1.0
    friction: float = 0.01
    stress: bool = False

    def step(
        self,
        estimator: EnergyEstimator,
        state: MDState,
        generator: torch.Generator | None = None,
    ) -> MDState:
        """The state one step later: B, A, O, A, forces, B."""
        dt = self.timestep
        graph = state.graph()
        target = target_temperature(
            self.temperature, state.step, len(state.structures), state.masses.device
        )

        # B, A
        velocities = state.velocities + 0.5 * dt * state.accelerations()
        positions = state.positions + 0.5 * dt * velocities

        # O: exact solution of the friction and the noise for dt
        decay = math.exp(-self.friction * dt)
        sigma = (
            BOLTZMANN * graph.unpool_structures(target) / (KINETIC * state.masses)
        ).sqrt()
        noise = torch.randn(
            velocities.shape,
            generator=generator,
            dtype=torch.float64,
            device=velocities.device,
        )
        change = (decay - 1) * velocities + math.sqrt(1 - decay**2) * sigma[
            :, None
        ] * noise
        change = _without_drift(graph, state.masses, change)
        before = replace(state, velocities=velocities).kinetic_energy()
        velocities = velocities + change
        after = replace(state, velocities=velocities).kinetic_energy()

        # A, forces, B
        positions = positions + 0.5 * dt * velocities
        state = replace(
            state, velocities=velocities, work=_work(state) + after - before
        )
        state = _evaluate(estimator, state, positions, state.lattice, self.stress)
        velocities = state.velocities + 0.5 * dt * state.accelerations()

        return replace(
            state, velocities=velocities, step=state.step + 1, time=state.time + dt
        )

    def conserved(self, state: MDState) -> Float[torch.Tensor, "n_struct"]:
        """Total energy minus the energy given by the thermostat, in eV."""
        energy = state.prediction.energy.double() + state.kinetic_energy()
        return energy - _work(state)


@dataclass(frozen=True)
class Bussi:
    """Constant temperature (NVT), stochastic velocity rescaling, as ASE's Bussi.

    The velocities of each structure are rescaled before each step of velocity
    Verlet so that its kinetic energy follows the canonical distribution: the
    dynamics between two rescalings is not perturbed.

    Args:
        temperature: Temperature in K, see target_temperature.
        timestep: Time step in fs.
        tau: Time of relaxation of the kinetic energy to the target, in fs.
        stress: Whether to compute the stress at each step, for the pressure
            of the observables (an equation of state); it costs a little
            more. The volume does not change.
    """

    temperature: Temperature
    timestep: float = 1.0
    tau: float = 100.0
    stress: bool = False

    def step(
        self,
        estimator: EnergyEstimator,
        state: MDState,
        generator: torch.Generator | None = None,
    ) -> MDState:
        """The state one step later: velocities rescaled, then velocity Verlet."""
        state = _rescale_velocities(
            state, self.temperature, self.timestep, self.tau, generator
        )
        return _verlet(estimator, state, self.timestep, self.stress)

    def conserved(self, state: MDState) -> Float[torch.Tensor, "n_struct"]:
        """Total energy minus the energy given by the thermostat, in eV."""
        energy = state.prediction.energy.double() + state.kinetic_energy()
        return energy - _work(state)


def _work(state: MDState) -> torch.Tensor:
    if state.work is None:
        return torch.zeros_like(state.volume())
    return state.work


def _rescale_velocities(
    state: MDState,
    temperature: Temperature,
    dt: float,
    tau: float,
    generator: torch.Generator | None,
) -> MDState:
    """Velocities rescaled by the thermostat of Bussi, with its work."""
    target = target_temperature(
        temperature, state.step, len(state.structures), state.masses.device
    )
    factor = _bussi_factor(state, target, dt, tau, generator)
    kinetic = state.kinetic_energy()
    velocities = state.velocities * state.graph().unpool_structures(factor)[:, None]

    return replace(
        state,
        velocities=velocities,
        work=_work(state) + (factor**2 - 1) * kinetic,
    )


@dataclass(frozen=True)
class StochasticCellRescaling:
    """Constant temperature and pressure (NPT), isotropic stochastic cell rescaling.

    The thermostat is the one of Bussi. At each step, after the first half
    of the kick and the drift of velocity Verlet, the logarithm of the volume
    of each cell moves by

        dε = -(β/τ_p) (P₀ - P - k_B T / V) dt + sqrt(2 k_B T β dt / (V τ_p)) ξ

    with P the pressure of the stress of the previous step and of the
    velocities, and the cell and the positions are scaled by exp(dε/3), the
    velocities by exp(-dε/3). The shape of the cell does not change.

    Args:
        temperature: Temperature in K, see target_temperature.
        pressure: Pressure in GPa, of all the structures or of each one.
        timestep: Time step in fs.
        tau: Time of relaxation of the thermostat, in fs.
        tau_p: Time of relaxation of the volume, in fs.
        compressibility: Compressibility β in 1/GPa: it sets with tau_p how
            fast the volume moves, not its fluctuations, which are the ones of
            the model. 0.01 /GPa is the order of most solids.
    """

    temperature: Temperature
    pressure: float | torch.Tensor = 0.0
    timestep: float = 1.0
    tau: float = 100.0
    tau_p: float = 1000.0
    compressibility: float = 0.01
    stress: bool = field(default=True, init=False)

    def step(
        self,
        estimator: EnergyEstimator,
        state: MDState,
        generator: torch.Generator | None = None,
    ) -> MDState:
        """The state one step later: velocities rescaled, then velocity Verlet
        with the cell rescaled before the forces."""
        if state.prediction.stress is None:
            state = _evaluate(estimator, state, state.positions, state.lattice, True)

        state = _rescale_velocities(
            state, self.temperature, self.timestep, self.tau, generator
        )

        def barostat(state: MDState) -> MDState:
            return self._rescale_cell(state, generator)

        return _verlet(estimator, state, self.timestep, self.stress, barostat)

    def _rescale_cell(
        self, state: MDState, generator: torch.Generator | None
    ) -> MDState:
        dt = self.timestep
        device = state.masses.device
        n_struct = len(state.structures)
        target = target_temperature(self.temperature, state.step, n_struct, device)
        pressure = (
            torch.as_tensor(self.pressure, dtype=torch.float64, device=device).expand(
                n_struct
            )
            * GPA
        )
        compressibility = self.compressibility / GPA
        volume = state.volume()
        thermal = BOLTZMANN * target

        internal = state.pressure() * GPA
        noise = torch.randn(
            n_struct, generator=generator, dtype=torch.float64, device=device
        )
        log_volume = (
            -(compressibility / self.tau_p)
            * (pressure - internal - thermal / volume)
            * dt
            + (2 * thermal * compressibility * dt / (volume * self.tau_p)).sqrt()
            * noise
        )

        scale = (log_volume / 3).exp()
        per_atom = state.graph().unpool_structures(scale)[:, None]

        return replace(
            state,
            positions=state.positions * per_atom,
            lattice=state.lattice * scale[:, None, None],
            velocities=state.velocities / per_atom,
        )

    def conserved(self, state: MDState) -> Float[torch.Tensor, "n_struct"]:
        """Not computed for the barostat: NaN."""
        return torch.full_like(state.volume(), math.nan)


@dataclass(frozen=True)
class Observables:
    """Quantities of each structure at a step, or at the steps recorded.

    Attributes:
        step: Step, shape () or (n_records,).
        time: Time in fs.
        potential_energy: Energy of the estimator in eV, shape (n_struct,) or
            (n_records, n_struct), and so on.
        kinetic_energy: Kinetic energy in eV.
        temperature: Temperature in K.
        pressure: Pressure in GPa, NaN without stress.
        volume: Volume of the cell in Å³.
        conserved: Quantity conserved by the integrator in eV, see
            Integrator.conserved.
    """

    step: torch.Tensor
    time: torch.Tensor
    potential_energy: torch.Tensor
    kinetic_energy: torch.Tensor
    temperature: torch.Tensor
    pressure: torch.Tensor
    volume: torch.Tensor
    conserved: torch.Tensor

    @classmethod
    def of(cls, state: MDState, integrator: Integrator) -> Observables:
        """Observables of a state, on the CPU."""
        return cls(
            step=torch.tensor(state.step),
            time=torch.tensor(state.time, dtype=torch.float64),
            potential_energy=state.prediction.energy.double().cpu(),
            kinetic_energy=state.kinetic_energy().cpu(),
            temperature=state.temperature().cpu(),
            pressure=state.pressure().cpu(),
            volume=state.volume().cpu(),
            conserved=integrator.conserved(state).cpu(),
        )

    @classmethod
    def stack(cls, records: Sequence[Observables]) -> Observables:
        """Observables of several steps, a first dimension of steps."""
        if not records:
            raise ValueError("no observables to stack")

        stacked = [
            torch.stack([getattr(record, field.name) for record in records])
            for field in fields(cls)
        ]
        return cls(*stacked)


Observer = Callable[[MDState, Observables], None]


class Recorder:
    """Observer keeping the observables of the steps it is called at.

    Attributes:
        records: Observables of each step recorded.
        frames: Structures of each step recorded, on the CPU, with their
            potential energy as total_energy, if frames is True.
    """

    def __init__(self, frames: bool = False):
        self.records: list[Observables] = []
        self.frames: list[Structures] | None = [] if frames else None

    def __call__(self, state: MDState, observables: Observables) -> None:
        self.records.append(observables)
        if self.frames is not None:
            structures = state.structures.to("cpu")
            self.frames.append(
                replace(
                    structures,
                    total_energy=observables.potential_energy.to(
                        structures.total_energy.dtype
                    ),
                )
            )

    def observables(self) -> Observables:
        """Observables of the steps recorded, shape (n_records, n_struct)."""
        return Observables.stack(self.records)


def run(
    estimator: EnergyEstimator,
    state: MDState,
    integrator: Integrator,
    steps: int,
    observers: Sequence[Observer] = (),
    *,
    interval: int = 1,
    generator: torch.Generator | None = None,
) -> MDState:
    """Run steps of molecular dynamics.

    Args:
        estimator: Estimator of the forces.
        state: State to start from, see initial_state.
        integrator: VelocityVerlet, Langevin, Bussi or StochasticCellRescaling.
        steps: Number of steps.
        observers: Called with the state and its observables at the first
            state and every interval steps, Recorder for instance.
        interval: Number of steps between two calls of the observers.
        generator: Random generator of the thermostats, on the device of the
            structures, the global one if None.

    Returns:
        The state after the steps.
    """
    for k in range(steps + 1):
        if observers and k % interval == 0:
            observables = Observables.of(state, integrator)
            for observer in observers:
                observer(state, observables)
        if k == steps:
            break
        state = integrator.step(estimator, state, generator)

    return state
