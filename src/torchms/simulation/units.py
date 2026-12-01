"""Units of the simulations: Å, eV, u (atomic mass unit), fs, K, and GPa for pressures.

They are the units of ASE, except for time (fs) and pressure (GPa). The
constants are derived from the SI values of CODATA 2018, the ones of
scipy.constants.

Examples:
    Kinetic energy of an atom of carbon at 0.01 Å/fs (1000 m/s), in eV:

    >>> round(0.5 * 12.011 * 0.01**2 * KINETIC, 6)
    0.062243
"""

# CODATA 2018, exact since the redefinition of the SI in 2019 except the
# atomic mass unit
_ELEMENTARY_CHARGE = 1.602176634e-19  # C, so 1 eV = this many J
_ATOMIC_MASS = 1.66053906660e-27  # kg
_BOLTZMANN_SI = 1.380649e-23  # J/K

ANGSTROM = 1e-10  # m
FEMTOSECOND = 1e-15  # s

BOLTZMANN = _BOLTZMANN_SI / _ELEMENTARY_CHARGE
"""Boltzmann constant in eV/K: k_B T is in eV."""

KINETIC = _ATOMIC_MASS * (ANGSTROM / FEMTOSECOND) ** 2 / _ELEMENTARY_CHARGE
"""Energy in eV of a mass of 1 u at a speed of 1 Å/fs squared, 103.6 eV:
the kinetic energy of an atom is KINETIC m v² / 2, and its acceleration in
Å/fs² is F / (KINETIC m) for a force F in eV/Å."""

GPA = 1e9 * ANGSTROM**3 / _ELEMENTARY_CHARGE
"""A pressure of 1 GPa in eV/Å³: a pressure p in GPa is p * GPA in eV/Å³."""
