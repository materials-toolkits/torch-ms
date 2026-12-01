"""Relaxation of structures at 0 K, to the nearest minimum of the energy.

A batch is relaxed at once with FIRE (Bitzek et al., Phys. Rev. Lett. 97,
170201, 2006), each structure with its own time step and mixing, as ASE's
FIRE. The cell is relaxed with the positions as by ASE's FrechetCellFilter:
the variables of a cell are the logarithm of its deformation from the initial
cell, so that its forces are consistent with the derivatives of the energy.
A structure leaves the batch when it has converged, the others go on.

```python
model = OrbV3.from_pretrained("orb-v3-conservative-inf-mpa", device="cuda")
estimator = EnergyEstimator(model)
relaxation = relax(estimator, structures.to("cuda"))
relaxed = relaxation.structures[relaxation.converged]
```
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import torch
from jaxtyping import Bool, Float, Int

from torchms.data.batching import Structures
from torchms.graph.geometry import cartesian
from torchms.graph.graph import Graph
from torchms.models.estimator.energy import EnergyEstimator
from torchms.models.estimator.forces import Prediction
from torchms.simulation.units import GPA


@dataclass(frozen=True)
class Config:  # pylint: disable=too-many-instance-attributes
    """Parameters of the relaxation. The ones of FIRE are the defaults of ASE.

    Args:
        fmax: The relaxation of a structure has converged when no force is
            larger than fmax, in eV/Å: the force on each atom and, with the
            cell, each row of the force on the variables of the cell, as ASE.
        max_steps: Number of steps after which a structure which has not
            converged stops.
        cell: Whether the cell is relaxed with the positions. The structures
            must then be periodic along their three lattice vectors.
        pressure: External pressure in GPa: the enthalpy E + pV is minimized.
        hydrostatic: Only the volume of the cell changes, not its shape.
        constant_volume: Only the shape of the cell changes, its volume about
            not, as ASE: it is only exact to first order.
        cell_factor: Scale of the variables of the cell. The number of atoms of
            each structure by default.
        dt: Initial time step of FIRE.
        dt_max: Largest time step.
        n_min: Number of steps going downhill before the time step increases.
        f_inc: Factor of the increase of the time step.
        f_dec: Factor of the decrease of the time step after going uphill.
        alpha_start: Initial mixing of the velocity with the force.
        f_alpha: Factor of the decrease of the mixing.
        max_step: Largest move of all the variables of a structure in a step,
            the norm of their displacement, in Å.
    """

    fmax: float = 0.05
    max_steps: int = 1000
    cell: bool = True
    pressure: float = 0.0
    hydrostatic: bool = False
    constant_volume: bool = False
    cell_factor: float | None = None
    dt: float = 0.1
    dt_max: float = 1.0
    n_min: int = 5
    f_inc: float = 1.1
    f_dec: float = 0.5
    alpha_start: float = 0.1
    f_alpha: float = 0.99
    max_step: float = 0.2


@dataclass(frozen=True)
class Relaxation:
    """Structures at the end of their relaxation.

    Attributes:
        structures: Relaxed structures, their atoms wrapped in the cell along
            the periodic lattice vectors, with their total_energy.
        prediction: Energy, forces and stress (with the cell) of the relaxed
            structures, in eV, eV/Å and eV/Å³.
        converged: Whether each structure has converged, shape (n_struct,).
        steps: Number of steps of each structure, shape (n_struct,).
    """

    structures: Structures
    prediction: Prediction
    converged: Bool[torch.Tensor, "n_struct"]
    steps: Int[torch.Tensor, "n_struct"]


@dataclass(frozen=True)
class Step:
    """Structures still relaxing at a step, given to the observer of relax.

    Attributes:
        step: Number of steps done.
        index: Index of each structure in the batch given to relax.
        structures: The structures, at this step.
        prediction: Their energy, forces and stress.
        fmax: Largest force of each structure, see Config.fmax.
    """

    step: int
    index: Int[torch.Tensor, "n"]
    structures: Structures
    prediction: Prediction
    fmax: Float[torch.Tensor, "n"]


@dataclass(frozen=True)
class _State:  # pylint: disable=too-many-instance-attributes
    """Variables of the structures still relaxing, in double precision.

    The positions are the ones in the initial cell, as the ones of ASE's
    FrechetCellFilter: the atoms are at positions @ F^T, the cell is
    lattice @ F^T, F = exp(log_deformation).
    """

    index: Int[torch.Tensor, "n"]
    atoms: Int[torch.Tensor, "n_atoms"]
    structures: Structures
    lattice: Float[torch.Tensor, "n 3 3"]
    positions: Float[torch.Tensor, "n_atoms 3"]
    log_deformation: Float[torch.Tensor, "n 3 3"]
    velocity: Float[torch.Tensor, "n_atoms 3"]
    cell_velocity: Float[torch.Tensor, "n 3 3"]
    dt: Float[torch.Tensor, "n"]
    alpha: Float[torch.Tensor, "n"]
    downhill: Int[torch.Tensor, "n"]

    @classmethod
    def start(cls, structures: Structures, config: Config) -> _State:
        """State of structures before the first step."""
        device = structures.device()
        n_struct, n_atoms = len(structures), len(structures.z)
        zeros_cell = torch.zeros(n_struct, 3, 3, dtype=torch.float64, device=device)

        return cls(
            index=torch.arange(n_struct, device=device),
            atoms=torch.arange(n_atoms, device=device),
            structures=structures,
            lattice=structures.lattice.double(),
            positions=structures.positions().double(),
            log_deformation=zeros_cell,
            velocity=torch.zeros(n_atoms, 3, dtype=torch.float64, device=device),
            cell_velocity=zeros_cell,
            dt=torch.full((n_struct,), config.dt, dtype=torch.float64, device=device),
            alpha=torch.full(
                (n_struct,), config.alpha_start, dtype=torch.float64, device=device
            ),
            downhill=torch.zeros(n_struct, dtype=torch.int64, device=device),
        )

    def deformation(self) -> Float[torch.Tensor, "n 3 3"]:
        """Deformation F of each cell from the initial one."""
        # pylint: disable-next=not-callable
        return torch.linalg.matrix_exp(self.log_deformation)

    def moved(
        self,
    ) -> tuple[Float[torch.Tensor, "n_atoms 3"], Float[torch.Tensor, "n 3 3"]]:
        """Current positions and cells, in double precision."""
        transpose = self.deformation().transpose(1, 2)
        positions = cartesian(self.positions, transpose, self.structures.batch)
        return positions, self.lattice @ transpose

    def current(self) -> Structures:
        """The structures at the current positions and cell."""
        positions, lattice = self.moved()
        # pylint: disable-next=not-callable
        x = cartesian(positions, torch.linalg.inv(lattice), self.structures.batch)

        dtype = self.structures.x.dtype
        return replace(self.structures, lattice=lattice.to(dtype), x=x.to(dtype))

    def keep(self, kept: Bool[torch.Tensor, "n"]) -> _State:
        """The state of some of the structures, in their order."""
        atoms = kept[self.structures.batch]
        index = kept.nonzero().squeeze(1)

        return _State(
            index=self.index[kept],
            atoms=self.atoms[atoms],
            structures=self.structures.select(index),
            lattice=self.lattice[kept],
            positions=self.positions[atoms],
            log_deformation=self.log_deformation[kept],
            velocity=self.velocity[atoms],
            cell_velocity=self.cell_velocity[kept],
            dt=self.dt[kept],
            alpha=self.alpha[kept],
            downhill=self.downhill[kept],
        )


def _cell_forces(
    state: _State, stress: torch.Tensor, config: Config
) -> Float[torch.Tensor, "n 3 3"]:
    """Forces on the logarithm of the deformation, as FrechetCellFilter of ASE.

    They are the derivative of exp(X) contracted with the gradient of the
    energy with respect to the deformation, computed by autograd.
    """
    lattice = state.lattice @ state.deformation().transpose(1, 2)
    volume = torch.linalg.det(lattice).abs()  # pylint: disable=not-callable
    identity = torch.eye(3, dtype=stress.dtype, device=stress.device)
    pressure = config.pressure * GPA

    virial = -volume[:, None, None] * (stress + pressure * identity)
    if config.hydrostatic:
        trace = torch.diagonal(virial, dim1=1, dim2=2).sum(-1)
        virial = trace[:, None, None] / 3 * identity

    # pylint: disable-next=not-callable
    gradient = virial @ torch.linalg.inv(state.deformation().transpose(1, 2))

    with torch.enable_grad():
        log_deformation = state.log_deformation.detach().requires_grad_(True)
        # pylint: disable-next=not-callable
        contracted = (torch.linalg.matrix_exp(log_deformation) * gradient).sum()
        (forces,) = torch.autograd.grad(contracted, log_deformation)

    if config.constant_volume:
        trace = torch.diagonal(forces, dim1=1, dim2=2).sum(-1)
        forces = forces - trace[:, None, None] / 3 * identity

    return forces


def _norm(
    graph: Graph, atoms: torch.Tensor, cell: torch.Tensor | None
) -> Float[torch.Tensor, "n"]:
    """Sum of the products of two vectors of the variables of each structure."""
    total = graph.aggregate_nodes_to_structures(atoms.sum(-1))
    if cell is not None:
        total = total + cell.sum((1, 2))
    return total


def _cell_factor(state: _State, config: Config) -> Float[torch.Tensor, "n"]:
    """Scale of the variables of the cell of each structure."""
    if config.cell_factor is None:
        return state.structures.num_atoms.double()
    return torch.full_like(state.dt, config.cell_factor)


def _generalized_forces(
    state: _State, prediction: Prediction, config: Config
) -> tuple[Float[torch.Tensor, "n_atoms 3"], Float[torch.Tensor, "n 3 3"] | None]:
    """Forces on the variables of FIRE: the positions in the initial cell, and
    the cell (None without it)."""
    # forces on the positions in the initial cell: forces @ F
    atom_forces = cartesian(
        prediction.forces.double(), state.deformation(), state.structures.batch
    )
    if not config.cell:
        return atom_forces, None

    assert prediction.stress is not None
    cell_forces = _cell_forces(state, prediction.stress.double(), config)
    return atom_forces, cell_forces / _cell_factor(state, config)[:, None, None]


class _Results:  # pylint: disable=too-many-instance-attributes
    """The structures which have stopped, filled as they stop."""

    def __init__(self, structures: Structures, cell: bool):
        device = structures.device()
        n_struct, n_atoms = len(structures), len(structures.z)

        self.structures = structures
        self.positions = torch.zeros(n_atoms, 3, dtype=torch.float64, device=device)
        self.lattice = torch.zeros(n_struct, 3, 3, dtype=torch.float64, device=device)
        self.energy = torch.zeros(n_struct, dtype=torch.float64, device=device)
        self.forces = torch.zeros(n_atoms, 3, dtype=torch.float64, device=device)
        self.stress = (
            torch.zeros(n_struct, 3, 3, dtype=torch.float64, device=device)
            if cell
            else None
        )
        self.converged = torch.zeros(n_struct, dtype=torch.bool, device=device)
        self.steps = torch.zeros(n_struct, dtype=torch.int64, device=device)

    def store(
        self,
        state: _State,
        prediction: Prediction,
        stopped: Bool[torch.Tensor, "n"],
        *,
        done: Bool[torch.Tensor, "n"],
        step: int,
    ) -> None:
        """Keep the structures which stop at a step."""
        index = state.index[stopped]
        atoms = stopped[state.structures.batch]
        positions, lattice = state.moved()

        self.positions[state.atoms[atoms]] = positions[atoms]
        self.lattice[index] = lattice[stopped]
        self.energy[index] = prediction.energy.double()[stopped]
        self.forces[state.atoms[atoms]] = prediction.forces.double()[atoms]
        if self.stress is not None and prediction.stress is not None:
            self.stress[index] = prediction.stress.double()[stopped]
        self.converged[index] = done[stopped]
        self.steps[index] = step

    def relaxation(self) -> Relaxation:
        """The relaxation, once every structure has stopped."""
        relaxed = _relaxed(self.structures, self.positions, self.lattice, self.energy)
        prediction = Prediction(self.energy, self.forces, self.stress)
        return Relaxation(relaxed, prediction, self.converged, self.steps)


def relax(
    estimator: EnergyEstimator,
    structures: Structures,
    config: Config | None = None,
    observer: Callable[[Step], None] | None = None,
) -> Relaxation:
    """Relax structures to the nearest minimum of the energy of an estimator.

    Args:
        estimator: Estimator of the energy, the forces and the stress.
        structures: Structures to relax, on the device of the estimator.
        config: Parameters of the relaxation, Config() by default.
        observer: Called at each step with the structures still relaxing.

    Returns:
        The structures relaxed, in the order given, whether they have
        converged and their number of steps.

    Raises:
        ValueError: If the cell is relaxed and a structure is not periodic
            along its three lattice vectors.
    """
    config = Config() if config is None else config
    structures = structures.without_graphs()
    state = _State.start(structures, config)
    results = _Results(structures, config.cell)

    for step in range(config.max_steps + 1):
        current = state.current()
        prediction = estimator.forces(current, stress=config.cell)
        graph = Graph.without_edges(current.num_atoms)
        atom_forces, cell_forces = _generalized_forces(state, prediction, config)

        largest = graph.aggregate_nodes_to_structures(atom_forces.norm(dim=-1), "amax")
        if cell_forces is not None:
            largest = torch.maximum(largest, cell_forces.norm(dim=-1).amax(-1))
        if observer is not None:
            observer(Step(step, state.index, current, prediction, largest))

        done = largest < config.fmax
        stopped = done | (step == config.max_steps)
        if stopped.any():
            results.store(state, prediction, stopped, done=done, step=step)
            if bool(stopped.all()):
                break

            atoms = stopped[current.batch]
            state = state.keep(~stopped)
            graph = Graph.without_edges(state.structures.num_atoms)
            atom_forces = atom_forces[~atoms]
            cell_forces = None if cell_forces is None else cell_forces[~stopped]

        state = _fire(
            state, graph, (atom_forces, cell_forces), first=step == 0, config=config
        )

    return results.relaxation()


def _adapt(
    state: _State,
    graph: Graph,
    forces: tuple[torch.Tensor, torch.Tensor | None],
    config: Config,
) -> _State:
    """Velocities mixed with the forces, or stopped going uphill, and new time
    steps, as ASE's FIRE after its first step."""
    atom_forces, cell_forces = forces
    velocity, cell_velocity = state.velocity, state.cell_velocity
    with_cell = cell_forces is not None

    power = _norm(
        graph,
        atom_forces * velocity,
        cell_forces * cell_velocity if with_cell else None,
    )
    force_norm = _norm(
        graph, atom_forces**2, cell_forces**2 if with_cell else None
    ).sqrt()
    velocity_norm = _norm(
        graph, velocity**2, cell_velocity**2 if with_cell else None
    ).sqrt()

    going_down = power > 0
    # mixing of the velocity with the direction of the force, or stop
    keep = torch.where(going_down, 1 - state.alpha, 0.0)
    push = torch.where(going_down, state.alpha * velocity_norm / force_norm, 0.0)

    velocity = graph.unpool_structures(keep)[:, None] * velocity
    velocity = velocity + graph.unpool_structures(push)[:, None] * atom_forces
    if cell_forces is not None:
        cell_velocity = keep[:, None, None] * cell_velocity
        cell_velocity = cell_velocity + push[:, None, None] * cell_forces

    faster = going_down & (state.downhill > config.n_min)
    dt = torch.where(
        faster,
        (state.dt * config.f_inc).clamp(max=config.dt_max),
        torch.where(going_down, state.dt, state.dt * config.f_dec),
    )
    alpha = torch.where(
        faster,
        state.alpha * config.f_alpha,
        torch.where(going_down, state.alpha, config.alpha_start),
    )

    return replace(
        state,
        velocity=velocity,
        cell_velocity=cell_velocity,
        dt=dt,
        alpha=alpha,
        downhill=torch.where(going_down, state.downhill + 1, 0),
    )


def _fire(
    state: _State,
    graph: Graph,
    forces: tuple[torch.Tensor, torch.Tensor | None],
    *,
    first: bool,
    config: Config,
) -> _State:
    """One step of FIRE for each structure, as ASE's FIRE.step."""
    if not first:
        state = _adapt(state, graph, forces, config)
    atom_forces, cell_forces = forces
    dt = state.dt

    velocity = state.velocity + graph.unpool_structures(dt)[:, None] * atom_forces
    move = graph.unpool_structures(dt)[:, None] * velocity
    cell_velocity, cell_move = state.cell_velocity, None
    if cell_forces is not None:
        cell_velocity = cell_velocity + dt[:, None, None] * cell_forces
        cell_move = dt[:, None, None] * cell_velocity

    length = _norm(graph, move**2, None if cell_move is None else cell_move**2).sqrt()
    scale = (config.max_step / length).clamp(max=1.0)

    positions = state.positions + graph.unpool_structures(scale)[:, None] * move
    log_deformation = state.log_deformation
    if cell_move is not None:
        # the variables of the cell are cell_factor times the logarithm
        factor = scale / _cell_factor(state, config)
        log_deformation = log_deformation + factor[:, None, None] * cell_move

    return replace(
        state,
        positions=positions,
        log_deformation=log_deformation,
        velocity=velocity,
        cell_velocity=cell_velocity,
    )


def _relaxed(
    structures: Structures,
    positions: torch.Tensor,
    lattice: torch.Tensor,
    energy: torch.Tensor,
) -> Structures:
    """Structures at their final positions, wrapped along their periodic vectors."""
    # pylint: disable-next=not-callable
    x = cartesian(positions, torch.linalg.inv(lattice), structures.batch)
    periodic = structures.pbc[structures.batch]
    x = torch.where(periodic, x - x.floor(), x)

    dtype = structures.x.dtype
    return replace(
        structures,
        lattice=lattice.to(dtype),
        x=x.to(dtype),
        total_energy=energy.to(structures.total_energy.dtype),
    )
