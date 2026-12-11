"""
Module for sampling bond angles between bonded atoms.

The module provides :class:`AngleSampler` to sample bond angle histograms for
specified atom structures. It supports filtering by specific A-B-C triplets or
sampling all angles formed by the central atom B.
"""

import numpy as np
from ovito.data import BondsEnumerator, DataCollection

import porereax.utils as utils
from porereax.meta_sampler import _ATOM_SAMPLER_INIT_PARAMS, AtomSampler
from porereax.regions import Region
from porereax.utils import Substitution


@Substitution(params=_ATOM_SAMPLER_INIT_PARAMS)
class AngleSampler(AtomSampler):
    """
    Sampler class for angles formed by three atoms.

    Parameters
    ----------
    %(params)s
    num_bins : int
        Number of bins for histogram sampling.
    angle : str
        Angle of interested atoms. Supported: "all", "A-B-C" where A, B, C are
        atom identifiers.
    """

    def __init__(
        self,
        name_out: str,
        atoms: list[dict],
        dimension: str,
        region: Region,
        process_id: int,
        atom_lib: dict[str, int],
        masses: dict[str, float],
        num_frames: int,
        box: np.ndarray,
        system_properties: dict | None,
        num_bins: int,
        angle: str,
    ) -> None:
        valid_dimensions = ["Histogram"]
        if not isinstance(dimension, str) or dimension not in valid_dimensions:
            raise ValueError(f"AngleSampler does not support dimension {dimension}")
        if not isinstance(num_bins, (int)) or num_bins <= 0:
            raise ValueError(
                "AngleSampler requires a positive integer 'num_bins' parameter."
            )
        if not isinstance(angle, str):
            raise ValueError("AngleSampler requires 'angle' parameter to be a string.")
        if angle != "all":
            if len(angle.split("-")) != 3:
                raise ValueError(
                    "AngleSampler 'angle' parameter must be 'all' or in the "
                    "format 'A-B-C'."
                )
            angle_atoms = angle.split("-")
            for atom in angle_atoms:
                if atom not in atom_lib:
                    raise ValueError(
                        "AngleSampler 'angle' parameter contains unknown atom "
                        f"identifier '{atom}'."
                    )
            angle_list = [atom_lib[atom] for atom in angle_atoms]
        else:
            angle_list = []
        self._angle = angle_list
        self._num_bins = num_bins
        self._range = (0, 180)
        super().__init__(
            name_out,
            atoms,
            dimension,
            region,
            process_id,
            atom_lib,
            masses,
            num_frames,
            box,
            system_properties,
        )
        self._input.update(
            {"num_bins": num_bins, "range": self._range, "angle": angle_list}
        )

        # Remove atom structures with less than 3 atoms or not matching A-B-C
        # if specified
        molecules_to_remove = []
        for identifier, atoms_info in self._molecules.items():
            if self._angle and atoms_info["atom"] != self._angle[1]:
                molecules_to_remove.append(identifier)
            elif atoms_info["bonds"] is None or len(atoms_info["bonds"][0]) < 2:
                molecules_to_remove.append(identifier)
        for identifier in molecules_to_remove:
            del self._molecules[identifier]

        # Setup data
        for identifier in self._molecules:
            hist, bin_edges = np.histogram([], bins=self._num_bins, range=self._range)
            self._data[identifier] = {
                "num_frames": 0,
                "num_angles": 0,
                "mean_angle": 0.0,
                "std": 0.0,
                "hist": hist,
                "bin_edges": bin_edges,
            }

    def sample(
        self,
        frame_id: int,
        molecule_mask: dict[str, np.ndarray],
        molecule_bond_atoms: dict[str, np.ndarray],
        bond_mask: dict[str, np.ndarray],
        frame: DataCollection,
        bond_enum: BondsEnumerator,
        positions_transformed: np.ndarray,
    ) -> None:
        atom_types = np.asarray(frame.particles.particle_types)
        positions = np.asarray(frame.particles.positions)
        position_mask = self._region(positions)
        # Iterate over each molecule
        for identifier in self._molecules:
            mol_mask = position_mask & molecule_mask[identifier]
            atom_indices = np.where(mol_mask)[0]
            bonded_atoms = molecule_bond_atoms[identifier][atom_indices]
            if self._angle:
                atom_a_type = self._angle[0]
                atom_c_type = self._angle[2]
                bonded_types = atom_types[bonded_atoms]
            angles = []
            # Iterate over each pair of atoms in that molecule
            for i in range(bonded_atoms.shape[1]):
                for j in range(bonded_atoms.shape[1]):
                    if i == j:
                        continue
                    atom_a = bonded_atoms[:, i]
                    atom_b = atom_indices
                    atom_c = bonded_atoms[:, j]
                    # Filter for specific A-B-C triplet if specified
                    if self._angle:
                        mask_a = bonded_types[:, i] == atom_a_type
                        mask_c = bonded_types[:, j] == atom_c_type
                        valid_mask = mask_a & mask_c
                        atom_a = atom_a[valid_mask]
                        atom_b = atom_b[valid_mask]
                        atom_c = atom_c[valid_mask]
                    vec_ab = utils.min_image_convention(
                        positions[atom_a] - positions[atom_b], self._box
                    )
                    vec_cb = utils.min_image_convention(
                        positions[atom_c] - positions[atom_b], self._box
                    )
                    cos_angle = np.sum(vec_ab * vec_cb, axis=1) / (
                        np.linalg.norm(vec_ab, axis=1) * np.linalg.norm(vec_cb, axis=1)
                    )
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    angle_deg = np.degrees(np.arccos(cos_angle))
                    angles.extend(angle_deg.tolist())
            if angles:
                hist, _ = np.histogram(angles, bins=self._num_bins, range=self._range)
                self._data[identifier]["hist"] += hist
                self._data[identifier]["num_frames"] += 1
                self._data[identifier]["num_angles"] += len(angles)
                self._data[identifier]["mean_angle"] += np.sum(angles)
                self._data[identifier]["std"] += np.sum(np.array(angles) ** 2)

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        num_frames = np.sum(data["num_frames"])
        num_angles = np.sum(data["num_angles"])
        bin_edges = data["bin_edges"][0]

        # Compute mean and standard error of the mean (SEM)
        mean = np.sum(data["mean_angle"]) / num_angles if num_angles > 0 else np.nan
        worker_counts = np.array(data["num_angles"])
        worker_sums = np.array(data["mean_angle"])
        valid_workers = worker_counts > 0
        worker_means = worker_sums[valid_workers] / worker_counts[valid_workers]
        mean_std = (
            np.std(worker_means, ddof=1) / np.sqrt(len(worker_means))
            if len(worker_means) > 1
            else np.nan
        )

        # Normalise histogram and compute error on histogram bins
        hist = (
            np.sum(data["hist"], axis=0) / num_frames
            if num_frames > 0
            else np.zeros(self._num_bins)
        )  # mean counts per sampled frame
        worker_frames = np.array(data["num_frames"])[valid_workers]
        worker_hists = (
            np.array(data["hist"])[valid_workers] / worker_frames[:, np.newaxis]
        )
        hist_std = (
            np.std(worker_hists, axis=0, ddof=1) / np.sqrt(len(worker_hists))
            if len(worker_hists) > 1
            else np.full(self._num_bins, np.nan)
        )

        # Compute standard deviation of distribution
        std = np.sqrt(
            np.sum(data["std"]) / num_angles - mean**2 if num_angles > 0 else np.nan
        )

        return {
            "num_frames": num_frames,
            "num_angles": num_angles,
            "mean": mean,
            "hist": hist,
            "std": std,
            "mean_std": mean_std,
            "hist_std": hist_std,
            "bin_edges": bin_edges,
        }
