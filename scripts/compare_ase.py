"""Compare the relaxation and the molecular dynamics of torchms with the ones of ASE.

The same pretrained model computes the forces in both, through
torchms.simulation.calculator for ASE, so the differences are the ones of the
algorithms. Run inside the project environment, with the test split of
mp-20 in datasets/mp_20:

    uv run python scripts/compare_ase.py --device cuda

* Relaxation: structures of mp-20, their atoms moved by 0.05 Å and their
  cells strained by 2%, relaxed with FIRE and the Fréchet cell filter: the
  batch of torchms against ASE structure by structure (same algorithm), and
  against ASE's BFGS (another algorithm, the same minimum).
* NVT at 300 K: Bussi and Langevin of torchms against the ones of ASE, on
  supercells: mean and fluctuations of the temperature, mean potential energy.
* NPT at 300 K and 0 GPa: stochastic cell rescaling of torchms against the
  isotropic MTK barostat of ASE: mean volume, its fluctuations, mean pressure.

The results are printed and written to compare_ase.json in the output
directory.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.md.bussi import Bussi as AseBussi
from ase.md.langevin import Langevin as AseLangevin
from ase.md.nose_hoover_chain import IsotropicMTKNPT
from ase.optimize import BFGS, FIRE
from ase.units import GPa, fs

from torchms.data import Structures
from torchms.data.augmentation.actions import make_supercell
from torchms.data.hdf5 import HDF5Dataset
from torchms.graph.geometry import lattice_parameters
from torchms.models import MACE, OrbV3
from torchms.models.estimator import EnergyEstimator
from torchms.simulation.calculator import TorchmsCalculator, atoms_from_structures
from torchms.simulation.dynamics import (
    Bussi,
    Integrator,
    Langevin,
    Recorder,
    StochasticCellRescaling,
    initial_state,
    run,
)
from torchms.simulation.relax import Config, relax

MODELS = {"orb": (OrbV3, "orb-v3-conservative-inf-mpa"), "mace": (MACE, None)}
TEMPERATURE = 300.0
# the ensembles of compare_md, all by default
ENSEMBLES = ("bussi", "langevin", "npt")
# atoms of a supercell of the dynamics, at least
MIN_ATOMS = 64


def perturbed(structures: Structures, seed: int) -> Structures:
    """Structures with their atoms moved by 0.05 Å and their cells strained by 2%."""
    generator = torch.Generator().manual_seed(seed)
    identity = torch.eye(3)
    strain = 0.02 * torch.randn(len(structures), 3, 3, generator=generator)
    lattice = structures.lattice @ (identity + (strain + strain.transpose(1, 2)) / 2)
    moved = structures.positions() + 0.05 * torch.randn(
        structures.x.shape, generator=generator
    )
    inverse = torch.linalg.inv(lattice)[
        structures.batch
    ]  # pylint: disable=not-callable
    x = (moved.unsqueeze(-1) * inverse).sum(1)

    return replace(structures, lattice=lattice, x=x - x.floor())


def ase_relax(
    atoms: Atoms, optimizer: Any, fmax: float, max_steps: int
) -> tuple[int, bool]:
    """Relax atoms with an optimizer of ASE and the Fréchet filter.

    Returns:
        The number of steps, and whether the atoms converged.
    """
    dynamics = optimizer(FrechetCellFilter(atoms), logfile=None)
    converged = dynamics.run(fmax=fmax, steps=max_steps)
    return dynamics.nsteps, bool(converged)


def compare_relaxation(
    estimator: EnergyEstimator, structures: Structures, fmax: float, max_steps: int
) -> dict[str, Any]:
    """Native batched FIRE against ASE's FIRE and BFGS, structure by structure."""
    device = estimator.device
    start = time.perf_counter()
    relaxation = relax(
        estimator, structures.to(device), Config(fmax=fmax, max_steps=max_steps)
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    native_time = time.perf_counter() - start

    native = atoms_from_structures(relaxation.structures.to("cpu"))
    native_energy = relaxation.prediction.energy.cpu().numpy()
    native_lengths = lattice_parameters(relaxation.structures.lattice.cpu())[0].numpy()

    results: dict[str, Any] = {
        "structures": len(structures),
        "native": {
            "seconds": native_time,
            "converged": int(relaxation.converged.sum()),
            "mean_steps": float(relaxation.steps.double().mean()),
        },
    }

    for name, optimizer in (("fire", FIRE), ("bfgs", BFGS)):
        energies, lengths, steps, converged = [], [], [], []
        start = time.perf_counter()
        for atoms in atoms_from_structures(structures):
            atoms.calc = TorchmsCalculator(estimator)
            count, done = ase_relax(atoms, optimizer, fmax, max_steps)
            steps.append(count)
            converged.append(done)
            energies.append(atoms.get_potential_energy())
            lengths.append(atoms.cell.cellpar()[:3])
        elapsed = time.perf_counter() - start

        energy_difference = (np.array(energies) - native_energy) / np.array(
            [len(atoms) for atoms in native]
        )
        length_difference = np.abs(np.array(lengths) - native_lengths)
        results[name] = {
            "seconds": elapsed,
            "converged": int(np.sum(converged)),
            "mean_steps": float(np.mean(steps)),
            "same_steps": float(
                np.mean(np.array(steps) == relaxation.steps.cpu().numpy())
            ),
            "energy_per_atom_abs_median": float(np.median(np.abs(energy_difference))),
            "energy_per_atom_abs_max": float(np.abs(energy_difference).max()),
            "length_abs_median": float(np.median(length_difference)),
            "length_abs_max": float(length_difference.max()),
        }

    return results


def supercells(structures: Structures) -> Structures:
    """Each structure repeated to at least MIN_ATOMS atoms, as cubic as it goes."""
    lengths = lattice_parameters(structures.lattice)[0]
    repeat = torch.ones(len(structures), 3, dtype=torch.int64)
    for _ in range(64):
        atoms = structures.num_atoms * repeat.prod(dim=1)
        small = atoms < MIN_ATOMS
        if not small.any():
            break
        # the shortest side of the supercell grows
        shortest = (lengths * repeat).argmin(dim=1)
        repeat[small, shortest[small]] += 1

    return make_supercell(structures, repeat)


def statistics(values: np.ndarray) -> dict[str, list[float]]:
    """Mean and standard deviation over time of each structure."""
    return {"mean": values.mean(0).tolist(), "std": values.std(0).tolist()}


def native_md(
    estimator: EnergyEstimator,
    structures: Structures,
    integrator: Integrator,
    steps: int,
    seed: int,
    stress: bool = False,
) -> dict[str, Any]:
    """Statistics of the second half of a native run, all the structures at once."""
    device = estimator.device
    generator = torch.Generator(device).manual_seed(seed)
    state = initial_state(
        estimator, structures.to(device), TEMPERATURE, generator, stress=stress
    )
    recorder = Recorder()
    start = time.perf_counter()
    run(
        estimator,
        state,
        integrator,
        steps,
        [recorder],
        interval=10,
        generator=generator,
    )
    elapsed = time.perf_counter() - start

    observables = recorder.observables()
    half = len(observables.step) // 2
    atoms = structures.num_atoms.double().numpy()
    return {
        "seconds": elapsed,
        "temperature": statistics(observables.temperature[half:].numpy()),
        "energy_per_atom": statistics(
            observables.potential_energy[half:].numpy() / atoms
        ),
        "volume_per_atom": statistics(observables.volume[half:].numpy() / atoms),
        "pressure": statistics(observables.pressure[half:].numpy()),
    }


def observer(
    atoms: Atoms, frames: list[tuple[float, float, float, float]]
) -> Callable[[], None]:
    """Observer of a dynamics of ASE appending temperature, energy and volume
    per atom, and pressure, to frames."""

    def record() -> None:
        pressure = -atoms.get_stress(include_ideal_gas=True)[:3].mean() / GPa
        frames.append(
            (
                float(atoms.get_temperature()),
                float(atoms.get_potential_energy()) / len(atoms),
                float(atoms.get_volume()) / len(atoms),
                float(pressure),
            )
        )

    return record


def ase_md(
    estimator: EnergyEstimator,
    structures: Structures,
    dynamics: Callable[[Atoms], Any],
    steps: int,
    seed: int,
) -> dict[str, Any]:
    """Statistics of the second half of ASE's runs, structure by structure."""
    # the initial velocities of the native run, drawn with the same seed
    generator = torch.Generator(estimator.device).manual_seed(seed)
    state = initial_state(
        estimator, structures.to(estimator.device), TEMPERATURE, generator
    )
    velocities = state.velocities.cpu().numpy()
    masses = state.masses.cpu().numpy()
    ptr = structures.ptr.tolist()

    records: list[list[tuple[float, float, float, float]]] = []
    start = time.perf_counter()
    for i, atoms in enumerate(atoms_from_structures(structures)):
        atoms.calc = TorchmsCalculator(estimator)
        atoms.set_array("masses", masses[ptr[i] : ptr[i + 1]])
        atoms.set_velocities(velocities[ptr[i] : ptr[i + 1]] / fs)
        md = dynamics(atoms)
        frames: list[tuple[float, float, float, float]] = []
        md.attach(observer(atoms, frames), interval=10)
        md.run(steps)
        records.append(frames)
    elapsed = time.perf_counter() - start

    values = np.array(records).transpose(1, 0, 2)  # (time, structure, quantity)
    half = len(values) // 2
    return {
        "seconds": elapsed,
        "temperature": statistics(values[half:, :, 0]),
        "energy_per_atom": statistics(values[half:, :, 1]),
        "volume_per_atom": statistics(values[half:, :, 2]),
        "pressure": statistics(values[half:, :, 3]),
    }


def compare_md(
    estimator: EnergyEstimator,
    structures: Structures,
    steps: int,
    seed: int,
    ensembles: Sequence[str] = ENSEMBLES,
) -> dict[str, Any]:
    """Native thermostats and barostat against the ones of ASE."""
    dt = 2.0
    results = {}

    if "bussi" in ensembles:
        results["bussi"] = {
            "native": native_md(
                estimator, structures, Bussi(TEMPERATURE, dt, tau=100.0), steps, seed
            ),
            "ase": ase_md(
                estimator,
                structures,
                lambda atoms: AseBussi(
                    atoms,
                    dt * fs,
                    temperature_K=TEMPERATURE,
                    taut=100.0 * fs,
                    rng=np.random.default_rng(seed),
                ),
                steps,
                seed,
            ),
        }
    if "langevin" in ensembles:
        results["langevin"] = {
            "native": native_md(
                estimator,
                structures,
                Langevin(TEMPERATURE, dt, friction=0.01),
                steps,
                seed,
            ),
            "ase": ase_md(
                estimator,
                structures,
                lambda atoms: AseLangevin(
                    atoms,
                    dt * fs,
                    temperature_K=TEMPERATURE,
                    friction=0.01 / fs,
                    rng=np.random.default_rng(seed),
                ),
                steps,
                seed,
            ),
        }
    if "npt" in ensembles:
        results["npt"] = {
            "native": native_md(
                estimator,
                structures,
                StochasticCellRescaling(
                    TEMPERATURE, 0.0, dt, tau=100.0, tau_p=1000.0, compressibility=0.01
                ),
                steps,
                seed,
                stress=True,
            ),
            "ase": ase_md(
                estimator,
                structures,
                lambda atoms: IsotropicMTKNPT(
                    atoms,
                    dt * fs,
                    temperature_K=TEMPERATURE,
                    pressure_au=0.0,
                    tdamp=100.0 * fs,
                    pdamp=1000.0 * fs,
                ),
                steps,
                seed,
            ),
        }
    return results


def main() -> None:
    """Run the comparisons and write their results."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--dataset", default="datasets/mp_20/test.hdf5")
    parser.add_argument("--model", default="orb", choices=sorted(MODELS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--relax-structures", type=int, default=100)
    parser.add_argument("--md-structures", type=int, default=4)
    parser.add_argument("--md-steps", type=int, default=2000)
    parser.add_argument("--fmax", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=".")
    parser.add_argument("--skip-md", action="store_true")
    parser.add_argument(
        "--ensembles", nargs="+", choices=ENSEMBLES, default=list(ENSEMBLES)
    )
    args = parser.parse_args()

    model_class, weights = MODELS[args.model]
    model = model_class.from_pretrained(weights, device=args.device)
    estimator = EnergyEstimator(model)

    dataset = HDF5Dataset(args.dataset)
    structures = Structures.collate(
        [dataset[i] for i in range(args.relax_structures)]
    ).without_graphs()
    structures = perturbed(structures, args.seed)

    results: dict[str, Any] = {"model": weights or args.model, "device": args.device}
    results["relaxation"] = compare_relaxation(
        estimator, structures, args.fmax, args.max_steps
    )
    print(json.dumps(results["relaxation"], indent=2))

    if not args.skip_md:
        relaxed = relax(
            estimator,
            structures.select(torch.arange(args.md_structures)).to(args.device),
        ).structures.to("cpu")
        results["md"] = compare_md(
            estimator, supercells(relaxed), args.md_steps, args.seed, args.ensembles
        )
        print(json.dumps(results["md"], indent=2))

    output = Path(args.output) / "compare_ase.json"
    with open(output, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)


if __name__ == "__main__":
    main()
