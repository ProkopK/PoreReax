"""
Module for sampling bond angles between bonded atoms.

The module provides :class:`AngleSampler` to sample bond angle histograms for
specified atom structures. It supports filtering by specific A-B-C triplets or
sampling all angles formed by the central atom B.
"""

import numpy as np

import porereax.utils as utils
from porereax.meta_sampler import (
    _ATOM_SAMPLER_INIT_PARAMS,
    AtomSampler,
    FrameData,
    SamplerContext,
    _combine_histogram,
)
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
        context: SamplerContext,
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
                if atom not in context.atom_lib:
                    raise ValueError(
                        "AngleSampler 'angle' parameter contains unknown atom "
                        f"identifier '{atom}'."
                    )
            angle_list = [context.atom_lib[atom] for atom in angle_atoms]
        else:
            angle_list = []
        self._angle = angle_list
        self._num_bins = num_bins
        self._range = (0, 180)
        super().__init__(name_out, atoms, dimension, region, context)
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

    def sample(self, data: FrameData) -> None:
        positions = data.positions
        position_mask = self._region(positions)
        # Iterate over each molecule
        for identifier in self._molecules:
            mol_mask = position_mask & data.molecule_mask[identifier]
            atom_indices = np.where(mol_mask)[0]
            bonded_atoms = data.molecule_bond_atoms[identifier][atom_indices]
            if self._angle:
                atom_a_type = self._angle[0]
                atom_c_type = self._angle[2]
                bonded_types = data.atom_types[bonded_atoms]
            angles = []
            # Iterate over each unordered pair of bonded atoms, so that each
            # angle is counted once
            for i in range(bonded_atoms.shape[1]):
                for j in range(i + 1, bonded_atoms.shape[1]):
                    atom_a = bonded_atoms[:, i]
                    atom_b = atom_indices
                    atom_c = bonded_atoms[:, j]
                    # Filter for specific A-B-C triplet if specified, with the
                    # outer atoms in either order
                    if self._angle:
                        type_i = bonded_types[:, i]
                        type_j = bonded_types[:, j]
                        valid_mask = (
                            (type_i == atom_a_type) & (type_j == atom_c_type)
                        ) | ((type_i == atom_c_type) & (type_j == atom_a_type))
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
        return _combine_histogram(data, "num_angles", "mean_angle")
