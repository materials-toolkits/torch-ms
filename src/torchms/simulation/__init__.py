"""Relaxation at 0 K and molecular dynamics of structures with an energy model.

The forces and the stress are the ones of an EnergyEstimator
(torchms.models.estimator), derived from the energy of its model.

* relax: relaxation of the positions and of the cell, FIRE with the Fréchet
  cell filter, a batch at once;
* dynamics: molecular dynamics at constant energy (VelocityVerlet),
  temperature (Langevin, Bussi) or temperature and pressure
  (StochasticCellRescaling), a batch at once;
* calculator: ASE calculator of an EnergyEstimator, and conversions between
  ASE Atoms and Structures (requires ase);
* units: the units of the simulations (Å, eV, u, fs, K, GPa) and their constants.
"""
