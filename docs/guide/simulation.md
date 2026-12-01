# Relaxation and molecular dynamics

`torchms.simulation` relaxes structures at 0 K and runs molecular dynamics at a given
temperature and pressure with any pretrained model of the total energy: orb-v3, MACE, M3GNet,
MatterSim, CHGNet, GRACE and NequIP. A whole batch runs at once on the GPU, each structure
with its own temperature, pressure and convergence. An ASE calculator gives the same models
to the optimizers and integrators of ASE.

## Forces and stress

The forces and the stress are the derivatives of the energy of the model, computed by
autograd. The model is wrapped in an `EnergyEstimator`, which builds the graph of the model
from the coordinates at each call:

```{.python notest}
from torchms.models import OrbV3
from torchms.models.estimator import EnergyEstimator

model = OrbV3.from_pretrained("orb-v3-conservative-inf-mpa", device="cuda")
estimator = EnergyEstimator(model)

prediction = estimator.forces(structures.to("cuda"), stress=True)
prediction.energy    # (n_struct,) eV
prediction.forces    # (n_atoms, 3) eV/Å
prediction.stress    # (n_struct, 3, 3) eV/Å³, positive when stretched (ASE)
```

`EnergyEstimator.from_lematerial(model)` adds the correction of LeMat-Bulk to the energy: it
changes the energy only, not the forces nor the stress, and keeps the relaxed energies on the
scale of the hull of [Energy above the hull](energy.md). The stress needs structures periodic
along their three lattice vectors.

## Relaxation at 0 K

```{.python notest}
from torchms.simulation.relax import Config, relax

relaxation = relax(estimator, structures.to("cuda"), Config(fmax=0.05))

relaxation.structures      # relaxed, with their total_energy
relaxation.converged       # (n_struct,) bool
relaxation.steps           # (n_struct,) number of steps
relaxation.prediction      # energy, forces and stress at the end
```

The algorithm is FIRE with the Fréchet cell filter, the same steps as ASE's
`FIRE(FrechetCellFilter(atoms))`: the positions and the cell relax together, and a structure
has converged when no force, on an atom or on the cell, is larger than `fmax`. A structure
leaves the batch when it has converged.

| `Config` | Default | |
|---|---|---|
| `fmax` | 0.05 eV/Å | convergence |
| `max_steps` | 1000 | |
| `cell` | `True` | `False` relaxes the positions only (and molecules) |
| `pressure` | 0 GPa | the enthalpy E + pV is minimized |
| `hydrostatic` | `False` | the volume changes, not the shape |
| `constant_volume` | `False` | the shape changes, not the volume (to first order) |

## Molecular dynamics

```{.python notest}
import torch
from torchms.simulation.dynamics import Bussi, Recorder, initial_state, run

generator = torch.Generator("cuda").manual_seed(0)
state = initial_state(estimator, structures.to("cuda"), temperature=300.0, generator=generator)

recorder = Recorder()
state = run(
    estimator, state, Bussi(temperature=300.0, timestep=2.0), steps=10_000,
    observers=[recorder], interval=10, generator=generator,
)

observables = recorder.observables()
observables.temperature     # (n_records, n_struct) K
observables.potential_energy, observables.pressure, observables.volume
```

| Integrator | Ensemble | Parameters |
|---|---|---|
| `VelocityVerlet(timestep)` | NVE | |
| `Langevin(temperature, timestep, friction)` | NVT | friction 0.01 /fs |
| `Bussi(temperature, timestep, tau)` | NVT | tau 100 fs, the dynamics is not perturbed between rescalings |
| `StochasticCellRescaling(temperature, pressure, timestep, tau, tau_p, compressibility)` | NPT | pressure in GPa, tau_p 1000 fs, isotropic |

The time step is in fs, 1 or 2 fs for most crystals, less with hydrogen.

**Temperature.** `temperature` is a float in K, a tensor with one temperature per structure
(`torch.tensor([300.0, 600.0, 900.0])` runs three temperatures in one batch), or a schedule,
a function of the step: `linear_ramp(300.0, 1200.0, steps=5000)` heats, the reverse anneals.
`initial_state` draws the velocities from the distribution of Maxwell and Boltzmann at the
initial temperature, without motion of the centre of mass. The temperature of a structure
of N atoms counts 3N − 3 degrees of freedom.

**Pressure.** The barostat scales the cell and the positions of each structure; the pressure
is the one of the stress of the model and of the velocities. `compressibility` (1/GPa) and
`tau_p` set how fast the volume moves, not its fluctuations, which are the ones of the model.
At constant volume, `VelocityVerlet`, `Langevin` and `Bussi` compute the stress with
`stress=True`, for the pressure of the observables: an equation of state is the mean pressure
of NVT runs at several volumes.

**Observables.** `Recorder(frames=True)` also keeps the structures of each record, which
`HDF5Dataset.from_structures` saves. The positions of `state.positions` are not wrapped in the
cell: they give the displacement of the atoms, for a diffusion coefficient.

**Conserved quantity.** `observables.conserved` is the total energy for `VelocityVerlet`, and
the total energy minus the energy given by the thermostat for `Langevin` and `Bussi`: its
drift measures the error of the time step.

## With ASE

```bash
pip install "torchms[ase] @ git+https://github.com/materials-toolkits/torch-ms.git"
```

```{.python notest}
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from torchms.simulation.calculator import TorchmsCalculator

atoms.calc = TorchmsCalculator(estimator)
BFGS(FrechetCellFilter(atoms)).run(fmax=0.05)
```

`structures_from_atoms` and `atoms_from_structures` convert between `Atoms` and
`Structures`. ASE runs one structure at a time; the native relaxation and dynamics run a batch.
The [design note](../design/simulation.md) compares both.
