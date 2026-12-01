# Relaxation and molecular dynamics

`torchms.simulation` relaxes structures and runs molecular dynamics with the energy models of
the library. This note gives the choices made and how they were checked; the
[user guide](../guide/simulation.md) shows how to use it.

## Forces and stress

The models predict the total energy only. The forces and the stress are its derivatives,
computed by autograd in `torchms.models.estimator.forces`: the cell L becomes L (I + ε) and the
positions r become r (I + ε), the fractional coordinates are fixed, and at ε = 0

    forces = −∂E/∂r        stress = (1/V) sym(∂E/∂ε)

with the sign of ASE: the stress is positive when the cell is stretched, and the pressure is
minus a third of its trace. The graph of the model is built again from the coordinates at each
call, so that it is differentiable with respect to them; nothing in `torchms.graph` and in the
forward of the seven energy models breaks the gradient (no `detach`, no `.item()`).

Checked against central differences of the energy, in double precision, for the seven models
(their parameters shifted at random, so that no readout is zero) and for a Lennard-Jones
potential: agreement to 1e-6 of the largest force and 1e-5 of the largest stress, no net force
on a cell, the same forces for a structure alone and in a batch, after a translation, and with
or without the correction of the estimator, which changes the energy only.

`EnergyEstimator` builds the graph of the configuration of its model, which may differ from
the one of its `config.yaml` (NequIP-OAM-S has a cutoff of 4.5 Å, not 6 Å). It refuses ALIGNN,
whose output is a formation energy: `PretrainedModel.ENERGY` says which models give a total
energy.

## Relaxation

FIRE (Bitzek et al. 2006) with the defaults of ASE, the cell relaxed with the positions as by
ASE's `FrechetCellFilter`: the variables of a cell are `cell_factor · log F`, F its
deformation from the initial cell, and their forces are the derivative of `exp` (its Fréchet
derivative) contracted with the virial. The derivative of `torch.linalg.matrix_exp` is given by
autograd; F is kept as `exp(X)`, so no matrix logarithm is needed.

A structure has converged when no force on an atom, and no row of the force on its cell, is
larger than `fmax`, as ASE's convergence test on the filter. It then leaves the batch
(`Structures.select`), so that the cost follows the structures still relaxing; each structure
has its own time step, mixing and count of steps downhill.

On the same forces, the steps are the ones of ASE: the positions of every step agree to 1e-15 Å
without the cell, and to 1e-10 Å with it (`torch.linalg.matrix_exp` against
`scipy.linalg.expm`), and the number of steps is the same.

## Molecular dynamics

| Integrator | Ensemble | Algorithm |
|---|---|---|
| `VelocityVerlet` | NVE | velocity Verlet, the steps of ASE's `VelocityVerlet` |
| `Langevin` | NVT | BAOAB (Leimkuhler and Matthews 2013): the friction and the noise solved exactly for the step; the random forces of a structure do not move its centre of mass |
| `Bussi` | NVT | stochastic velocity rescaling (Bussi, Donadio and Parrinello 2007), rescaling before each step of velocity Verlet as ASE's `Bussi` |
| `StochasticCellRescaling` | NPT | the thermostat of Bussi and the isotropic stochastic cell rescaling of Bernetti and Bussi (2020) |

The positions and velocities are in double precision; the structures given to the model are in
its precision, with their atoms wrapped in the cell (the coordinates of an atom which has
diffused far keep their precision). The graph is built at each step: the neighbours change.

The barostat moves the logarithm of the volume of each cell by

    dε = −(β/τ_p)(P₀ − P − k_B T/V) dt + sqrt(2 k_B T β dt/(V τ_p)) ξ

after the first half kick and the drift of velocity Verlet, with the pressure of the stress of
the previous step and of the velocities; the cell and the positions are scaled by exp(dε/3),
the velocities by exp(−dε/3). The forces are computed once per step. The cell keeps its shape:
the anisotropic version (Del Tatto et al. 2022), for cells whose shape changes with the
temperature, is not implemented.

The random numbers come from a `torch.Generator` given to `initial_state` and `run`: a run is
reproduced with the same seed. The sum of the squares of normal numbers of the thermostat of
Bussi (a χ² of 3N − 4 degrees of freedom) is drawn as normal numbers summed by structure, which
a generator controls, rather than by `torch.distributions`, which does not take one.

Checked with a Lennard-Jones potential on supercells of argon, many structures in a batch:

- NVE: drift of the total energy below 1e-4 of the kinetic energy over 600 fs at 2 fs; the
  trajectory of ASE's `VelocityVerlet` over 100 steps to 1e-9 Å.
- NVT, Langevin and Bussi, structures at 20, 50 and 80 K in the same batch: mean temperature of
  each within 5%, fluctuations of the temperature those of the canonical ensemble
  (var(T)/T² = 2/(3N − 3)), drift of the conserved quantity below 1% of the kinetic energy.
- A linear ramp of the temperature is followed.
- NPT at 0 and 0.3 GPa in the same batch: mean pressure within 0.03 GPa of its target, the cell
  smaller at the higher pressure, its shape unchanged.
- NPT at 60 K (`--full`): mean volume within 0.03% of the one of the exact NPT ensemble,
  computed from the pressures of NVT runs at fixed volumes.

## Against ASE, with orb-v3

`scripts/compare_ase.py` runs the same model (orb-v3-conservative-inf-mpa, single precision, on
a laptop GPU) through the calculator of ASE and natively.

**Relaxation**, 100 structures of the test split of mp-20, atoms moved by 0.05 Å and cells
strained by 2%, `fmax` 0.02 eV/Å:

| | Time | Converged in 500 steps | Mean steps |
|---|---|---|---|
| torchms `relax`, the batch at once | 34 s | 99 / 100 | 59.3 |
| ASE `FIRE`, one structure at a time | 81 s | 99 / 100 | 59.3 |
| ASE `BFGS`, one structure at a time | 50 s | 100 / 100 | 35.4 |

The relaxed structures of ASE against the ones of torchms:

| | Same number of steps | Energy difference, median (max) | Lattice length difference, median (max) |
|---|---|---|---|
| ASE `FIRE` | 100 / 100 | 2e-7 (2e-4) eV/atom | 3e-7 (0.06) Å |
| ASE `BFGS` | 0 / 100 (another algorithm) | 3e-5 (2e-3) eV/atom | 0.004 (0.94) Å |

FIRE of torchms takes the steps of ASE's FIRE: the same number of steps for every structure,
and, for the median, the same result to the precision of the model (single). The maximum
differences are rounding differences grown over many steps. On the GPU, single precision is
not reproducible from run to run: in an earlier run, one structure took a different number
of steps with torchms and with ASE (99 / 100 the same). BFGS takes fewer steps and finds the same minimum for most structures, another one
for a few. The batch is 2.4 times faster than ASE's FIRE on the same GPU.

**NVT at 300 K**, 4 supercells of the relaxed structures (64 to 80 atoms), 2 fs, 4 ps,
statistics of the last 2 ps:

| | Mean temperature (K) | Std (K) | Energy (eV/atom) |
|---|---|---|---|
| `Bussi` | 306, 317, 299, 305 | 33, 32, 36, 26 | −3.414, −8.239, −4.879, −6.121 |
| ASE `Bussi` | 306, 304, 305, 303 | 40, 27, 34, 27 | −3.413, −8.240, −4.878, −6.123 |
| `Langevin` | 313, 300, 298, 295 | 26, 26, 28, 23 | −3.413, −8.241, −4.879, −6.123 |
| ASE `Langevin` | 290, 311, 302, 302 | 30, 34, 29, 21 | −3.416, −8.240, −4.878, −6.122 |

The canonical standard deviation of the temperature is 300 · sqrt(2/(3N − 3)) ≈ 33 to 37 K for
these sizes. Both agree within the statistical error of runs this short.

**NPT at 300 K and 0 GPa**, the same supercells (72, 72, 64 and 84 atoms), `tau_p` 1000 fs,
compressibility 0.01/GPa, 40 ps, statistics of the last 20 ps, against ASE's
`IsotropicMTKNPT` (`pdamp` 1000 fs). The reference is V₀, the volume of zero pressure of NVT
runs (Bussi, `stress=True`) at five fixed volumes, without barostat:

| | Structure 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| V₀ from NVT (Å³/atom) | 34.566 | 18.120 | 11.480 | 20.823 |
| ASE `IsotropicMTKNPT`, mean volume against V₀ | −0.02% | +0.04% | +0.03% | −0.02% |
| `StochasticCellRescaling`, mean volume against V₀ | +0.14% | +0.26% | +0.35% | +0.14% |
| its statistical error | 0.8% | 0.14% | 0.16% | 0.5% |
| its mean pressure (GPa) | −0.03 | −0.32 | −0.52 | −0.08 |
| bulk modulus from the NVT runs (GPa) | 16 | 127 | 149 | 28 |

Both barostats keep the temperature (297 to 302 K) and the volume within 0.4% of V₀. Their
mean volumes do not converge at the same rate:

- The equations of MTK are deterministic, and the momentum of its barostat stays bounded: the
  time average of the pressure is the target, to the error of the fast fluctuations only, and
  so is the volume (0.04% here).
- Stochastic cell rescaling adds noise to the volume. The time average of the pressure it is
  driven by is the target up to the mean of that noise, whose standard deviation is
  sqrt(2 k_B T τ_p / (β V t)) over a time t: 0.13 to 0.24 GPa over 20 ps here, the error of
  the table divided by the compressibility of the structure. The deviations of the two stiff
  structures are about two of these errors, those of the two soft ones a fraction of one:
  20 ps cannot tell a bias of 0.3% from chance.

The mean volume of the exact NPT ensemble is the reference which tells them apart:
`test_barostat_samples_the_npt_volume` (run with `--full`, 5 min) computes it for argon at
60 K from the pressure of NVT runs, as the mean of p(V) ∝ exp(−(F(V) + P V)/k_B T) with
P = −dF/dV, and runs the barostat on 32 copies: their mean volume is within 0.03% of it
(statistical error 0.07%), also with a time step of 1 fs. In a cell of 32 atoms of argon, the
volume fluctuates by 2% and P(V) is curved: this mean is 0.6% below the volume of zero pressure.
The barostat samples the NPT ensemble; to compare its mean volume with ASE's on a real model
to 0.1%, the run must be about four times longer, or the structures repeated in the batch.

With 4 structures, the dynamics of torchms (230 s for 2000 steps of the batch) is not faster
than ASE structure by structure (250 s): the graph built at each step dominates. A neighbour
list kept for several steps (a skin) would lower it.

## Units

Å, eV, u, fs, K, and GPa for pressures (`torchms.simulation.units`, CODATA 2018). ASE uses the
values of CODATA 2014 by default: the atomic mass unit differs by 2e-9, which is the
difference of the kinetic energies of the two after the same steps.
