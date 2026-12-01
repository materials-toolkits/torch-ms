"""Estimation of the total energy and of the energy above the hull of crystal structures."""

from __future__ import annotations

import os

import numpy as np
import torch
import tqdm
from jaxtyping import Float, Int

from torchms.data.batching import Structures
from torchms.data.hdf5 import HDF5Dataset
from torchms.data.hull import Hull, energy_above_reference, load_hull
from torchms.extras import import_extra
from torchms.graph.transforms import attached_graph
from torchms.models.estimator.calibration import load_correction
from torchms.models.estimator.forces import Prediction, energy_forces_stress
from torchms.models.estimator.pretrained import PretrainedModel

# Estimator of the energies of LeMat-Bulk, see EnergyEstimator.from_lematerial.
# Files of the Hugging Face dataset repository materials-toolkits/lematerial,
# https://huggingface.co/datasets/materials-toolkits/lematerial
LEMATERIAL_REPOSITORY = "materials-toolkits/lematerial"
# correction of each pretrained weights, fitted on the structures of LeMat-Bulk
# (compatible_pbe) from the Materials Project and Alexandria
LEMATERIAL_CORRECTIONS = {
    "orb-v3-conservative-inf-mpa": "energy_correction_orb.hdf5",
}
# convex hull of the structures of LeMat-Bulk (compatible_pbe) from the
# Materials Project and Alexandria; the structures from OQMD are left out
LEMATERIAL_HULL = "hull.hdf5"
LEMATERIAL_HULL_SOURCE = (
    "convex hull of LeMat-Bulk compatible_pbe, structures of the Materials Project "
    "and Alexandria only (OQMD left out)"
)


def to_device(structures: Structures, device: torch.device | str) -> Structures:
    """Copy of structures with its tensors on a device, see Structures.to."""
    return structures.to(device)


def atom_batches(
    num_atoms: Int[np.ndarray, "n"], max_atoms: int
) -> list[tuple[int, int]]:
    """Split consecutive structures in batches of about max_atoms atoms.

    Returns:
        (start, stop) of each batch. A batch is closed by the structure with
        which it reaches max_atoms atoms.

    Examples:
        >>> atom_batches(np.array([4, 4, 4, 10, 1, 1]), max_atoms=8)
        [(0, 2), (2, 4), (4, 6)]
    """
    bounds = [0]
    count = 0

    for i, atoms in enumerate(np.asarray(num_atoms).tolist()):
        count += atoms
        if count >= max_atoms:
            bounds.append(i + 1)
            count = 0

    if bounds[-1] != len(num_atoms):
        bounds.append(len(num_atoms))

    return list(zip(bounds[:-1], bounds[1:]))


def _num_atoms(
    dataset: HDF5Dataset | Structures, indices: Int[np.ndarray, "n"]
) -> Int[np.ndarray, "n"]:
    """Number of atoms of the structures selected, in the order of indices."""
    if isinstance(dataset, Structures):
        return dataset.num_atoms.cpu().numpy()[indices]

    # the arrays of the file have a row per structure of the file
    return dataset.dataset("num_atoms")[:][dataset.rows(indices)]


def _atomic_numbers(
    dataset: HDF5Dataset | Structures, indices: Int[np.ndarray, "n"]
) -> Int[np.ndarray, "n_atoms"]:
    """Atomic numbers of the atoms of the structures selected, in their order."""
    if isinstance(dataset, Structures):
        first = dataset.ptr[:-1].cpu().numpy()[indices]
        z = dataset.z.cpu().numpy()
    else:
        first = dataset.dataset("ptr")[:][dataset.rows(indices)]
        z = dataset.dataset("z")[:]

    num_atoms = _num_atoms(dataset, indices)
    start = np.cumsum(num_atoms) - num_atoms
    return z[np.repeat(first - start, num_atoms) + np.arange(int(num_atoms.sum()))]


def _batch(
    dataset: HDF5Dataset | Structures, indices: Int[np.ndarray, "n"]
) -> Structures:
    """Batch of the structures selected, on the device of the dataset."""
    if isinstance(dataset, Structures):
        # the graph is not selected with the structures: the estimator builds it
        index = torch.as_tensor(indices, device=dataset.device())
        return dataset.without_graphs().select(index)

    return dataset[indices]


def _described_weights(model: PretrainedModel) -> str:
    """Weights of a model, as named in an error."""
    if model.weights is None:
        return "a model without pretrained weights"
    return f'"{model.weights}"'


class EnergyEstimator:
    """Total energy and energy above the hull of crystal structures, from a
    pretrained model.

    The estimator does not load its model: it is given one, loaded with the
    from_pretrained of its class. Any model whose forward gives the total
    energy of each structure in eV can be used (OrbV3, MACE, NequIP...), not
    ALIGNN, which gives a formation energy.

    The energy is predicted by the model for the structure as given (it is not
    relaxed), then corrected by an energy per atom of each element fitted on a
    dataset (see torchms.models.estimator.calibration), to be comparable with
    the energies of this dataset. With a convex hull of the same dataset (see
    torchms.data.hull), it gives the energy above this hull.

    from_lematerial loads the estimator of the energies of LeMat-Bulk, for
    orb-v3-conservative-inf-mpa: its correction and its hull are the ones of
    the structures of LeMat-Bulk from the Materials Project and Alexandria.
    They do not use the structures from OQMD, whose energies are shifted for
    some elements: for them the estimated energy is on the scale of the two
    other sources, not the energy stored in LeMat-Bulk.

    Args:
        model: Pretrained model of the total energy, on the device the
            estimator runs on.
        correction: Correction in eV/atom indexed by atomic number, shape
            (128,), or None for the energy of the model.
        hull: Convex hull the estimated energies are compared to, or None.
        hull_source: Description of where the hull comes from, shown by
            repr(estimator).

    Attributes:
        transform: Transform attaching to structures the graph the model
            reads, the one of the class of the model. The estimator applies it
            to the structures it is given without a graph; give it to a
            dataset to build the graphs when the structures are loaded.
        hull_source: Where the hull comes from: the file it was loaded from
            and, for from_lematerial, the structures it was built with.

    Energy above the convex hull of LeMat-Bulk:

    ```python
    model = OrbV3.from_pretrained("orb-v3-conservative-inf-mpa", device="cuda")
    estimator = EnergyEstimator.from_lematerial(model)
    print(estimator.hull_source)

    # batch of structures on the device of the model
    above = estimator.energy_above_hull(structures)

    # dataset, or batch of structures on any device
    energy, above = estimator.predict_energy_above_hull(HDF5Dataset("structures.hdf5"))
    ```
    """

    def __init__(
        self,
        model: PretrainedModel,
        correction: Float[np.ndarray, "128"] | None = None,
        hull: Hull | None = None,
        hull_source: str | None = None,
    ):
        if not model.ENERGY:
            raise ValueError(
                f"{type(model).__name__} does not predict the total energy "
                "of a structure"
            )

        self.model = model
        # the graph of the configuration of the model, which may differ from the
        # one of its config.yaml (NequIP-OAM-S)
        self.transform = type(model).transform(model.config)
        self.device = next(model.parameters()).device
        self.correction: torch.Tensor | None = None
        self.hull = hull
        self.hull_source = hull_source if hull is not None else None

        if correction is not None:
            self.correction = torch.tensor(
                correction, dtype=torch.float64, device=self.device
            )

    @classmethod
    def from_files(
        cls,
        model: PretrainedModel,
        correction_file: str | os.PathLike | None = None,
        hull_file: str | os.PathLike | None = None,
    ) -> EnergyEstimator:
        """Estimator of a model, with a correction and a hull read from files.

        Args:
            model: Pretrained model of the total energy, see EnergyEstimator.
            correction_file: Correction saved by
                torchms.models.estimator.calibration.save_correction.
            hull_file: Hull saved by torchms.data.hull.save_hull.

        Raises:
            ValueError: If the correction was fitted for other weights than the
                ones of the model, the name stored in its attribute "model".
        """
        correction = None

        if correction_file is not None:
            correction, _, attributes = load_correction(correction_file)
            fitted_for = attributes.get("model")

            if fitted_for is not None and fitted_for != model.weights:
                raise ValueError(
                    f'the correction was fitted for "{fitted_for}", '
                    f"not for {_described_weights(model)}"
                )

        hull = None if hull_file is None else load_hull(hull_file)
        hull_source = None if hull_file is None else f"file {os.fspath(hull_file)}"

        return cls(model, correction, hull, hull_source)

    @classmethod
    def from_lematerial(
        cls,
        model: PretrainedModel,
        hull: bool = True,
        revision: str | None = None,
    ) -> EnergyEstimator:
        """Load the estimator of the energies of LeMat-Bulk (PBE) for a model.

        A correction is fitted for some pretrained weights only, listed in
        LEMATERIAL_CORRECTIONS: orb-v3-conservative-inf-mpa. The correction and
        the hull are downloaded from the Hugging Face dataset repository
        materials-toolkits/lematerial:

        * "energy_correction_orb.hdf5": correction of the energies of
          orb-v3-conservative-inf-mpa, fitted on structures of LeMat-Bulk
          (compatible_pbe) from the Materials Project and Alexandria.
        * "hull.hdf5": convex hull of the structures of LeMat-Bulk
          (compatible_pbe) from the Materials Project and Alexandria, built
          from their DFT total energies by scripts/build_lematerial.py --hull.
          The structures of LeMat-Bulk from OQMD are left out: their energies
          are shifted for nine elements (Gd, Cu, Ni, Pu, Bi, Pa, Fe, Np, Re).
          It is not the hull of LeMat-Bulk-DFT-Hull-All, which mixes the three
          sources and gives the energy_above_hull stored in the dataset.

        Requires huggingface_hub (pip install torchms[hub]).

        Args:
            model: Pretrained model, loaded with weights which have a
                correction: `OrbV3.from_pretrained("orb-v3-conservative-inf-mpa")`.
            hull: If False the hull is not loaded: the estimator only gives
                total energies.
            revision: Revision of the repository, the last one by default.

        Raises:
            ValueError: If the weights of the model have no correction.
        """
        correction_file = LEMATERIAL_CORRECTIONS.get(model.weights or "")
        if correction_file is None:
            raise ValueError(
                f"no correction of LeMat-Bulk for {_described_weights(model)}, "
                "there is one for: " + ", ".join(LEMATERIAL_CORRECTIONS)
            )

        hub = import_extra(
            "huggingface_hub",
            "hub",
            "EnergyEstimator.from_lematerial, which downloads its correction "
            "and its hull from Hugging Face,",
            "Without it, files downloaded by other means are read with "
            "EnergyEstimator.from_files(model, correction_file, hull_file).",
        )

        def fetch(filename: str) -> str:
            if revision is None:
                return hub.hf_hub_download(
                    LEMATERIAL_REPOSITORY, filename, repo_type="dataset"
                )
            return hub.hf_hub_download(
                LEMATERIAL_REPOSITORY, filename, repo_type="dataset", revision=revision
            )

        estimator = cls.from_files(
            model,
            correction_file=fetch(correction_file),
            hull_file=fetch(LEMATERIAL_HULL) if hull else None,
        )

        if hull:
            estimator.hull_source = (
                f"{LEMATERIAL_HULL_SOURCE}: {LEMATERIAL_HULL} of the Hugging Face "
                f"dataset {LEMATERIAL_REPOSITORY}"
                + ("" if revision is None else f", revision {revision}")
            )

        return estimator

    def __repr__(self) -> str:
        correction = "none" if self.correction is None else "per element"
        hull = "none" if self.hull is None else self.hull_source or "unknown source"
        model = self.model.weights or type(self.model).__name__
        return (
            f"EnergyEstimator(model={model}, " f"correction={correction}, hull={hull})"
        )

    @torch.no_grad()
    def __call__(self, structures: Structures) -> Float[torch.Tensor, "n_struct"]:
        """Estimate the total energy of each structure of a batch, in eV.

        Structures must be on the device of the model. The model reads their
        graph: structures without a graph are given to the transform of the
        estimator first, structures with a graph are expected to have the one
        of this transform.
        """
        return self.energy(structures)

    def forces(self, structures: Structures, stress: bool = False) -> Prediction:
        """Estimate the energy, the forces on the atoms and the stress of structures.

        The forces and the stress are the derivatives of the energy of the
        model: the correction, constant for a composition, changes the energy
        only. The graph is built from the coordinates by the transform of the
        estimator: the one attached to the structures is not used.

        Args:
            structures: Batch of structures, on the device of the model.
            stress: Whether to compute the stress, see
                torchms.models.estimator.forces.Prediction. Only for structures
                periodic along their three lattice vectors.

        Returns:
            Energy in eV, forces in eV/Å and stress in eV/Å³, without gradient.
        """
        return energy_forces_stress(self.energy, structures.without_graphs(), stress)

    def energy(self, structures: Structures) -> Float[torch.Tensor, "n_struct"]:
        """Total energy of each structure in eV, differentiable, see __call__."""
        if structures.graph is None:
            structures = self.transform(structures)
        graph = attached_graph(structures, self)

        energy = self.model(structures)

        if self.correction is not None:
            # correction of each element, indexed by atomic number
            per_atom = self.correction[structures.z]
            energy = energy + graph.aggregate_nodes_to_structures(per_atom)

        return energy

    def predict(
        self,
        dataset: HDF5Dataset | Structures,
        indices: Int[np.ndarray, "n"] | None = None,
        max_atoms: int = 1500,
        progress: bool = False,
    ) -> Float[np.ndarray, "n"]:
        """Estimate the total energy of structures of a dataset, in eV.

        Args:
            dataset: Dataset of structures, or a batch of Structures on any
                device: its batches of max_atoms atoms are copied to the
                device of the model one at a time.
            indices: Structures to estimate, in ascending order, all by default.
            max_atoms: Number of atoms of a batch, limits the memory used.
            progress: Show a progress bar.

        Returns:
            Estimated total energy of each structure, in the order of indices.
        """
        if indices is None:
            indices = np.arange(len(dataset))
        indices = np.asarray(indices, dtype=np.int64)

        if len(indices) > 1 and (np.diff(indices) <= 0).any():
            raise ValueError("indices must be in ascending order")

        num_atoms = _num_atoms(dataset, indices)
        energy = np.zeros(len(indices), dtype=np.float64)

        progress_bar = tqdm.tqdm(
            total=len(indices), unit="struct", disable=not progress
        )
        for start, stop in atom_batches(num_atoms, max_atoms):
            structures = to_device(_batch(dataset, indices[start:stop]), self.device)
            energy[start:stop] = self(structures).cpu().numpy()
            progress_bar.update(stop - start)
        progress_bar.close()

        return energy

    def _reference_hull(self) -> Hull:
        if self.hull is None:
            raise ValueError(
                "the estimator has no hull: load one with from_lematerial or from_files"
            )
        return self.hull

    def energy_above_hull(
        self, structures: Structures, num_workers: int = 1
    ) -> Float[torch.Tensor, "n_struct"]:
        """Estimate the energy above the hull of each structure of a batch.

        Args:
            structures: Batch of structures, on the device of the model.
            num_workers: Number of processes computing the hulls.

        Returns:
            Energy above the hull in eV/atom. It is zero on the hull, negative
            for a structure estimated more stable than the hull, and NaN for a
            structure with an element absent from the hull.

        Raises:
            ValueError: If the estimator has no hull.
        """
        hull = self._reference_hull()
        energy = self(structures)

        above = energy_above_reference(
            hull,
            structures.z.cpu().numpy(),
            structures.num_atoms.cpu().numpy(),
            energy.cpu().numpy(),
            num_workers,
        )

        return torch.tensor(above, dtype=torch.float64, device=energy.device)

    def predict_energy_above_hull(
        self,
        dataset: HDF5Dataset | Structures,
        indices: Int[np.ndarray, "n"] | None = None,
        max_atoms: int = 1500,
        num_workers: int = 1,
        progress: bool = False,
    ) -> tuple[Float[np.ndarray, "n"], Float[np.ndarray, "n"]]:
        """Estimate the energy above the hull of structures of a dataset.

        Args:
            dataset: Dataset of structures, or a batch of Structures on any
                device: its batches of max_atoms atoms are copied to the
                device of the model one at a time.
            indices: Structures to estimate, in ascending order, all by default.
            max_atoms: Number of atoms of a batch, limits the memory used.
            num_workers: Number of processes computing the hulls.
            progress: Show a progress bar.

        Returns:
            Estimated total energy in eV and estimated energy above the hull in
            eV/atom (see energy_above_hull) of each structure, in the order of
            indices.

        Raises:
            ValueError: If the estimator has no hull.
        """
        hull = self._reference_hull()

        if indices is None:
            indices = np.arange(len(dataset))
        indices = np.asarray(indices, dtype=np.int64)

        energy = self.predict(dataset, indices, max_atoms, progress)

        above = energy_above_reference(
            hull,
            _atomic_numbers(dataset, indices),
            _num_atoms(dataset, indices),
            energy,
            num_workers,
            progress,
        )

        return energy, above
