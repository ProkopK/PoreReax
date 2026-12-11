"""
Module for sampling atomic and bond densities.

The module provides:

1. :class:`DensitySampler`: A class to sample atomic densities of specified
   atom structures.
2. :class:`BondDensitySampler`: A class to sample bond densities of specified
   bonds.
3. :class:`ReactionSampler`: A class to sample reaction events based on bond
   formation and breaking.

All samplers support multiple dimensions for density sampling:

- "Cartesian1D": Samples the density histogram along a specified Cartesian
  direction for the whole simulation box.
- "Cartesian2D": Samples the density histogram in a specified plane for the
  whole simulation box.
- "Time": Samples the number of atoms (with given bonds) or bonds per frame
- "Pore1D": Samples the density histogram along a specified direction in a
  cylindrical pore.
- "Pore2D": Samples the density histogram in a specified plane in a
  cylindrical pore.
"""

from typing import Literal

import numpy as np
from ovito.data import BondsEnumerator, DataCollection
from scipy.sparse import coo_matrix

import porereax.utils as utils
from porereax.meta_sampler import (
    _ATOM_SAMPLER_INIT_PARAMS,
    _BOND_SAMPLER_INIT_PARAMS,
    _NAME_OUT_PARAM,
    _SAMPLER_INIT_PARAMS,
    AtomSampler,
    BondSampler,
    _build_mol_dictionary,
    _validate_double_atoms,
)
from porereax.regions import Region
from porereax.utils import Substitution

_DIRECTION_PARAM = """
direction : str
    Direction options, depending on the dimension:

    - ("x", "y", or "z") for "Cartesian1D".
    - ("xy", "xz", or "yz") for "Cartesian2D".
    - ("r", "p", or "d") for "Pore1D".
    - ("rp", "rz", or "pz") for "Pore2D".
"""

type Dimension = Literal["Cartesian1D", "Cartesian2D", "Time", "Pore1D", "Pore2D"]


def _validate_dimension(dimension: Dimension, sampler_name: str) -> None:
    """Validate the dimension parameter."""
    valid_dimensions = {"Cartesian1D", "Cartesian2D", "Time", "Pore1D", "Pore2D"}
    if not isinstance(dimension, str) or dimension not in valid_dimensions:
        raise ValueError(f"{sampler_name} does not support dimension {dimension}")


def _validate_num_bins(num_bins: int, sampler_name: str) -> None:
    """Validate the num_bins parameter."""
    if not isinstance(num_bins, (int)) or num_bins <= 0:
        raise ValueError(
            f"{sampler_name} requires a positive integer 'num_bins' parameter."
        )


def _validate_conditions(conditions: dict, sampler_name: str) -> None:
    """Validate the conditions parameter."""
    if not isinstance(conditions, dict):
        raise ValueError(
            f"{sampler_name} requires a dictionary 'conditions' parameter."
        )


def _validate_condition_range(
    conditions: dict, condition_name: str, sampler_name: str
) -> None:
    """Validate a specific condition range (Charge, Angle, Bond Length)."""
    if condition_name in conditions:
        cond = conditions[condition_name]
        if not isinstance(cond, (list, tuple)) or len(cond) != 2 or cond[0] >= cond[1]:
            raise ValueError(
                f"{sampler_name} 'conditions' parameter '{condition_name}' "
                "must be a list or tuple of two numbers (min, max) with "
                "min < max."
            )


def _setup_data_structure(
    dimension: Dimension,
    direction: str,
    num_frames: int,
    num_bins: int,
    box: np.ndarray,
    sampler_name: str,
    system_properties: dict | None,
) -> dict:
    """
    Setup the data structure for a given dimension.

    Returns
    -------
    dict
        Data structure with initialised arrays and metadata.
    """
    if dimension == "Time":
        return {"densities": np.zeros(num_frames), "num_frames": 0}
    elif dimension == "Cartesian1D":
        if direction not in ["x", "y", "z"]:
            raise ValueError(
                f"{sampler_name} with 'Cartesian1D' dimension requires "
                "'direction' parameter to be one of 'x', 'y', or 'z'."
            )
        dir_index = {"x": 0, "y": 1, "z": 2}[direction]
        hist, bin_edges = np.histogram([], bins=num_bins, range=(0.0, box[dir_index]))
        return {
            "hist": hist,
            "bin_edges": bin_edges,
            "direction": dir_index,
            "num_frames": 0,
        }
    elif dimension == "Cartesian2D":
        if direction not in ["xy", "xz", "yz"]:
            raise ValueError(
                f"{sampler_name} with 'Cartesian2D' dimension requires "
                "'direction' parameter to be one of 'xy', 'xz', or 'yz'."
            )
        dir_indices = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[direction]
        x_edges: np.ndarray
        y_edges: np.ndarray
        hist2d, x_edges, y_edges = np.histogram2d(
            [],
            [],
            bins=num_bins,
            range=[[0.0, box[dir_indices[0]]], [0.0, box[dir_indices[1]]]],
        )
        return {
            "hist": hist2d,
            "x_edges": x_edges,
            "y_edges": y_edges,
            "direction": dir_indices,
            "num_frames": 0,
        }
    elif dimension.startswith("Pore"):
        if system_properties is None:
            raise ValueError(
                f"{sampler_name} with 'Pore' dimension requires a given system"
            )
        elif system_properties["type"] == "cylinder":
            center = system_properties["center"]
            max_r = np.min(
                [center[0], center[1], box[0] - center[0], box[1] - center[1]]
            )
            r2_edges = np.linspace(0.0, max_r**2, num_bins + 1)
            r_edges = np.sqrt(r2_edges)
            p_edges = np.linspace(-np.pi, np.pi, num_bins + 1)
            d_edges = np.linspace(-center[2] / 2, center[2] / 2, num_bins + 1)
            z_edges = np.linspace(0.0, box[2], num_bins + 1)
            if direction in ["r", "p", "d"] and dimension == "Pore1D":
                dir_index = {"r": 3, "p": 4, "d": 6}[direction]
                if direction == "r":
                    bin_edges = r_edges
                elif direction == "p":
                    bin_edges = p_edges
                else:  # direction == "d"
                    bin_edges = d_edges
                hist, _ = np.histogram([], bins=num_bins)
                return {
                    "hist": hist,
                    "bin_edges": bin_edges,
                    "direction": dir_index,
                    "num_frames": 0,
                }
            elif direction in ["rp", "rz", "pz"] and dimension == "Pore2D":
                dir_indices = {"rp": (3, 4), "rz": (3, 5), "pz": (4, 5)}[direction]
                if direction == "rp":
                    x_edges = r_edges
                    y_edges = p_edges
                elif direction == "rz":
                    x_edges = r_edges
                    y_edges = z_edges
                else:  # direction == "pz"
                    x_edges = p_edges
                    y_edges = z_edges
                hist2d, _, _ = np.histogram2d([], [], bins=num_bins)
                return {
                    "hist": hist2d,
                    "x_edges": x_edges,
                    "y_edges": y_edges,
                    "direction": dir_indices,
                    "num_frames": 0,
                }
            else:
                raise ValueError(
                    f"{sampler_name} with 'Pore' dimension requires "
                    "'direction' parameter to be one of 'r', 'p', 'd' for "
                    "'Pore1D' or 'rp', 'rz', 'pz' for 'Pore2D'."
                )
    raise ValueError(
        f"{sampler_name}: unsupported dimension '{dimension}' or system type."
    )


def _record_density(
    data: dict, dimension: Dimension, positions: np.ndarray, frame: int
) -> None:
    """
    Record density data for the current frame.

    Parameters
    ----------
    data : dict
        Data structure for this identifier.
    dimension : str
        Sampling dimension.
    positions : np.ndarray
        Positions to record (Nx3 array) or (Nx4 array) for Pore dimensions.
    frame : int
        Current frame number.
    """
    data["num_frames"] += 1

    if dimension == "Time":
        data["densities"][frame] = positions.shape[0]
    elif dimension == "Cartesian1D":
        direction = data["direction"]
        hist, _ = np.histogram(positions[:, direction], bins=data["bin_edges"])
        data["hist"] += hist
    elif dimension == "Cartesian2D":
        dir_x, dir_y = data["direction"]
        hist, _, _ = np.histogram2d(
            positions[:, dir_x],
            positions[:, dir_y],
            bins=[data["x_edges"], data["y_edges"]],
        )
        data["hist"] += hist
    elif dimension == "Pore1D":
        direction = data["direction"] - 3
        hist, _ = np.histogram(positions[:, direction], bins=data["bin_edges"])
        data["hist"] += hist
    elif dimension == "Pore2D":
        dir_x, dir_y = (data["direction"][0] - 3, data["direction"][1] - 3)
        hist, _, _ = np.histogram2d(
            positions[:, dir_x],
            positions[:, dir_y],
            bins=[data["x_edges"], data["y_edges"]],
        )
        data["hist"] += hist


def _hist_std(data: dict) -> np.ndarray:
    """
    Compute the error on the frame-normalised histogram bins.

    The error is the standard error of the mean over the workers' normalised
    histograms. Workers without recorded frames are skipped.

    Parameters
    ----------
    data : dict
        Dictionary containing data for a single identifier from each process.

    Returns
    -------
    np.ndarray
        Error per histogram bin, NaN if fewer than two workers recorded frames.
    """
    hists = np.array(data["hist"])
    worker_frames = np.array(data["num_frames"])
    valid_workers = worker_frames > 0
    worker_frames = worker_frames[valid_workers].reshape(
        (-1,) + (1,) * (hists.ndim - 1)
    )
    worker_hists = hists[valid_workers] / worker_frames
    if len(worker_hists) > 1:
        return np.std(worker_hists, axis=0, ddof=1) / np.sqrt(len(worker_hists))
    return np.full(hists.shape[1:], np.nan)


def _combine_density_data(data: dict, dimension: Dimension, num_bins: int) -> dict:
    """
    Combine one identifier's density data collected from multiple processes.

    Parameters
    ----------
    data : dict
        Dictionary containing data for a single identifier from each process.
    dimension : str
        Sampling dimension.
    num_bins : int
        Number of bins.

    Returns
    -------
    dict
        Combined data for this identifier.
    """
    combined = {}
    num_frames = np.sum(data["num_frames"])
    combined["num_frames"] = num_frames

    if dimension == "Time":
        combined["densities"] = np.concatenate(data["densities"])
    elif dimension == "Cartesian1D" or dimension == "Pore1D":
        combined["hist"] = (
            np.sum(data["hist"], axis=0) / num_frames
            if num_frames > 0
            else np.zeros(num_bins)
        )
        combined["hist_std"] = _hist_std(data)
        combined["bin_edges"] = data["bin_edges"][0]
        combined["direction"] = data["direction"][0]
    elif dimension == "Cartesian2D" or dimension == "Pore2D":
        combined["hist"] = (
            np.sum(data["hist"], axis=0) / num_frames
            if num_frames > 0
            else np.zeros((num_bins, num_bins))
        )
        combined["hist_std"] = _hist_std(data)
        combined["x_edges"] = data["x_edges"][0]
        combined["y_edges"] = data["y_edges"][0]
        combined["direction"] = data["direction"][0]
    return combined


@Substitution(params=_ATOM_SAMPLER_INIT_PARAMS, direction=_DIRECTION_PARAM)
class DensitySampler(AtomSampler):
    """
    Sampler class for atomic densities.

    Parameters
    ----------
    %(params)s
    num_bins : int
        Number of bins for histogram sampling.
    %(direction)s
    conditions : dict, optional
        Additional conditions for sampling.
        - "Charge": tuple (min_charge, max_charge)
        - "Angle": tuple (min_angle, max_angle) using angle type all
    """

    _dimension: Dimension

    def __init__(
        self,
        name_out: str,
        atoms: list[dict],
        dimension: Dimension,
        region: Region,
        process_id: int,
        atom_lib: dict[str, int],
        masses: dict[str, float],
        num_frames: int,
        box: np.ndarray,
        system_properties: dict | None,
        num_bins: int,
        direction: str,
        conditions: dict | None = None,
    ) -> None:
        conditions = conditions if conditions is not None else {}
        # Validate parameters
        _validate_dimension(dimension, "DensitySampler")
        _validate_num_bins(num_bins, "DensitySampler")
        _validate_conditions(conditions, "DensitySampler")
        _validate_condition_range(conditions, "Charge", "DensitySampler")
        _validate_condition_range(conditions, "Angle", "DensitySampler")

        self._num_bins = num_bins
        self._direction = direction
        self._conditions = conditions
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
            {
                "num_bins": num_bins,
                "direction": direction,
                "conditions": conditions,
            }
        )

        # Setup data
        for identifier in self._molecules:
            self._data[identifier] = _setup_data_structure(
                self._dimension,
                self._direction,
                num_frames,
                self._num_bins,
                box,
                "DensitySampler",
                self._system_properties,
            )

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
        positions = np.asarray(frame.particles.positions)
        position_mask = self._region(positions)
        for identifier in self._molecules:
            mol_mask = molecule_mask[identifier] & position_mask
            # Apply conditions
            if "Charge" in self._conditions:
                charges = (
                    np.asarray(frame.particles["Charge"])
                    if "Charge" in frame.particles
                    else np.zeros(frame.particles.count)
                )
                min_charge, max_charge = self._conditions["Charge"]
                charge_mask = (charges >= min_charge) & (charges <= max_charge)
                mol_mask = mol_mask & charge_mask
            if "Angle" in self._conditions:
                atom_indices = np.arange(positions.shape[0])
                angles = self._get_atom_angles(
                    atom_indices, positions, molecule_bond_atoms[identifier]
                )
                min_angle, max_angle = self._conditions["Angle"]
                angle_mask = (angles >= min_angle) & (angles <= max_angle)
                angle_mask = np.any(angle_mask, axis=1)
                mol_mask = mol_mask & angle_mask

            if self._dimension in ("Pore1D", "Pore2D"):
                atom_positions = positions_transformed[mol_mask]
            else:
                atom_positions = positions[mol_mask]
            _record_density(
                self._data[identifier],
                self._dimension,
                atom_positions,
                frame_id,
            )

    def _get_atom_angles(
        self, atom_indices: np.ndarray, positions: np.ndarray, bonded_atoms: np.ndarray
    ) -> np.ndarray:
        """
        Calculate angles for atoms based on their bonded neighbors.

        Parameters
        ----------
        atom_indices : np.ndarray
            Indices of the central atoms.
        positions : np.ndarray
            Array of atomic positions.
        bonded_atoms : np.ndarray
            Array of bonded atom indices for each central atom.

        Returns
        -------
        angles : np.ndarray
            Calculated angles in degrees for the central atoms.
        """
        angles = np.zeros(
            (bonded_atoms.shape[0], bonded_atoms.shape[1] * (bonded_atoms.shape[1] - 1))
        )
        for i in range(bonded_atoms.shape[1]):
            for j in range(bonded_atoms.shape[1]):
                if i == j:
                    continue
                atom_a = bonded_atoms[:, i]
                atom_b = atom_indices
                atom_c = bonded_atoms[:, j]
                vec_ab = utils.min_image_convention(
                    positions[atom_a] - positions[atom_b], self._box
                )
                vec_cb = utils.min_image_convention(
                    positions[atom_c] - positions[atom_b], self._box
                )
                # Zero-length vectors give NaN angles, which fail every condition
                with np.errstate(divide="ignore", invalid="ignore"):
                    cos_angle = np.sum(vec_ab * vec_cb, axis=1) / (
                        np.linalg.norm(vec_ab, axis=1) * np.linalg.norm(vec_cb, axis=1)
                    )
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle_deg = np.degrees(np.arccos(cos_angle))
                angles[:, i * (bonded_atoms.shape[1] - 1) + j - (1 if j > i else 0)] = (
                    angle_deg
                )
        return np.array(angles)

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        return _combine_density_data(data, self._dimension, self._num_bins)


@Substitution(params=_BOND_SAMPLER_INIT_PARAMS, direction=_DIRECTION_PARAM)
class BondDensitySampler(BondSampler):
    """
    Sampler class for bond densities.

    Parameters
    ----------
    %(params)s
    num_bins : int
        Number of bins for histogram sampling.
    %(direction)s
    conditions : dict, optional
        Additional conditions for sampling.
        - "Bond Length": tuple (min_length, max_length)
    """

    _dimension: Dimension

    def __init__(
        self,
        name_out: str,
        bonds: list[dict],
        dimension: Dimension,
        region: Region,
        process_id: int,
        atom_lib: dict[str, int],
        masses: dict[str, float],
        num_frames: int,
        box: np.ndarray,
        system_properties: dict | None,
        num_bins: int,
        direction: str,
        conditions: dict | None = None,
    ) -> None:
        conditions = conditions if conditions is not None else {}
        # Validate parameters
        _validate_dimension(dimension, "BondDensitySampler")
        _validate_num_bins(num_bins, "BondDensitySampler")
        _validate_conditions(conditions, "BondDensitySampler")
        _validate_condition_range(conditions, "Bond Length", "BondDensitySampler")

        self._num_bins = num_bins
        self._direction = direction
        self._conditions = conditions
        super().__init__(
            name_out,
            bonds,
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
            {
                "num_bins": num_bins,
                "direction": direction,
                "conditions": conditions,
            }
        )

        # Setup data
        for identifier in self._bonds:
            self._data[identifier] = _setup_data_structure(
                self._dimension,
                self._direction,
                num_frames,
                self._num_bins,
                box,
                "BondDensitySampler",
                self._system_properties,
            )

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
        bond_topology = np.asarray(frame.particles.bonds.topology)
        positions = np.asarray(frame.particles.positions)

        for identifier in self._bonds:
            bond_indices = bond_mask[identifier]

            bonds = bond_topology[bond_indices]
            bond_positions = positions[bonds]

            # Calculate bond midpoints
            bond_midpoints = utils.min_image_midpoint(
                bond_positions[:, 0, :], bond_positions[:, 1, :], self._box
            )

            # Apply Bond Length condition if specified
            if "Bond Length" in self._conditions:
                min_length, max_length = self._conditions["Bond Length"]
                bond_vectors = utils.min_image_convention(
                    bond_positions[:, 0, :] - bond_positions[:, 1, :], self._box
                )
                bond_lengths = np.linalg.norm(bond_vectors, axis=1)
                length_mask = (bond_lengths >= min_length) & (
                    bond_lengths <= max_length
                )
                bond_midpoints = bond_midpoints[length_mask]

            # Record density
            _record_density(
                self._data[identifier],
                self._dimension,
                bond_midpoints,
                frame_id,
            )

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        return _combine_density_data(data, self._dimension, self._num_bins)


@Substitution(
    params=_SAMPLER_INIT_PARAMS, direction=_DIRECTION_PARAM, name_out=_NAME_OUT_PARAM
)
class ReactionSampler(AtomSampler):
    """
    Sampler class for reaction events based on bond formation and breaking.

    Parameters
    ----------
    %(name_out)s
    reactions : list
        List of reactions to sample, each specified as a tuple of two
        dictionaries (reactant_dict, product_dict):
        Each dictionary should have keys:

        - "atom": str, the atom type string.
        - "bonds": list, optional, list of bonded atom types.
    %(params)s
    num_bins : int
        Number of bins for histogram sampling.
    %(direction)s
    position : str
        Position to sample for reaction events. Options:

        - "center": Sample at the midpoint of the reactant and product positions.
        - "reactant": Sample at the position of the reactant.
        - "product": Sample at the position of the product.
    """

    _dimension: Dimension

    def __init__(
        self,
        name_out: str,
        reactions: list[tuple[dict | None, dict | None]],
        dimension: Dimension,
        region: Region,
        process_id: int,
        atom_lib: dict[str, int],
        masses: dict[str, float],
        num_frames: int,
        box: np.ndarray,
        system_properties: dict | None,
        num_bins: int,
        direction: str,
        position: Literal["center", "reactant", "product"],
    ) -> None:
        # Validate parameters
        _validate_dimension(dimension, "ReactionSampler")
        _validate_num_bins(num_bins, "ReactionSampler")
        if position not in ["center", "reactant", "product"]:
            raise ValueError(
                "ReactionSampler requires 'position' parameter to be one of "
                "'center', 'reactant', or 'product'."
            )

        self._num_bins = num_bins
        self._direction = direction
        self._position = position

        # Extract atoms from reactions and validate format
        _validate_double_atoms(
            reactions, "ReactionSampler", "reactions", allow_none=True
        )
        atoms = []
        for reaction in reactions:
            reactant, product = reaction
            if reactant is not None:
                atoms.append(reactant)
            if product is not None:
                atoms.append(product)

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
            {
                "num_bins": num_bins,
                "direction": direction,
                "position": position,
            }
        )

        # Build reaction identifiers and setup data structures for each reaction
        self._reactions: dict[str, tuple[str, str]] = {}
        for reaction in reactions:
            reactant, product = reaction
            identifier_reactant = (
                _build_mol_dictionary(
                    reactant["atom"],
                    reactant.get("bonds", None),
                    atom_lib,
                    "Reaction Sampler",
                    True,
                )[0]
                if reactant is not None
                else "X"
            )
            identifier_product = (
                _build_mol_dictionary(
                    product["atom"],
                    product.get("bonds", None),
                    atom_lib,
                    "Reaction Sampler",
                    True,
                )[0]
                if product is not None
                else "X"
            )
            reaction_key = f"{identifier_reactant}-{identifier_product}"
            self._reactions[reaction_key] = (identifier_reactant, identifier_product)
            self._data[reaction_key] = _setup_data_structure(
                self._dimension,
                self._direction,
                num_frames - 1,
                self._num_bins,
                box,
                "ReactionSampler",
                self._system_properties,
            )
        self._input["reactions"] = self._reactions
        self._pre_positions: np.ndarray | None = None
        self._cur_positions: np.ndarray | None = None
        self._pre_molecule_mask: dict[str, np.ndarray] | None = None
        self._cur_molecule_mask: dict[str, np.ndarray] | None = None
        self._pre_bonds: coo_matrix | None = None
        self._cur_bonds: coo_matrix | None = None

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
        cur_topology = np.asarray(frame.particles.bonds.topology)

        self._pre_positions = self._cur_positions
        self._pre_molecule_mask = self._cur_molecule_mask
        self._pre_bonds = self._cur_bonds
        self._cur_positions = np.asarray(frame.particles.positions)
        self._cur_molecule_mask = {
            key: np.copy(value) for key, value in molecule_mask.items()
        }
        self._cur_bonds = coo_matrix(
            (np.ones(cur_topology.shape[0]), (cur_topology[:, 0], cur_topology[:, 1])),
            shape=(self._cur_positions.shape[0], self._cur_positions.shape[0]),
            dtype=bool,
        )
        if self._pre_positions is None:
            return
        assert self._pre_molecule_mask is not None and self._pre_bonds is not None

        if self._position == "center":
            positions = utils.min_image_midpoint(
                self._pre_positions, self._cur_positions, self._box
            )
        elif self._position == "reactant":
            positions = self._pre_positions
        elif self._position == "product":
            positions = self._cur_positions
        position_mask = self._region(positions)

        reaction_events = (self._pre_bonds - self._cur_bonds).tocoo()
        reaction_indices = np.unique(
            np.concatenate((reaction_events.row, reaction_events.col))
        )

        for reaction_key, (
            identifier_reactant,
            identifier_product,
        ) in self._reactions.items():
            reactant_mask = (
                self._pre_molecule_mask[identifier_reactant]
                if identifier_reactant != "X"
                else True
            )
            product_mask = (
                self._cur_molecule_mask[identifier_product]
                if identifier_product != "X"
                else True
            )
            reaction_mask = reactant_mask & product_mask & position_mask
            reaction_key_indices = reaction_indices[reaction_mask[reaction_indices]]

            if self._dimension in ("Pore1D", "Pore2D"):
                reaction_positions = positions_transformed[reaction_key_indices]
            else:
                reaction_positions = positions[reaction_key_indices]
            _record_density(
                self._data[reaction_key],
                self._dimension,
                reaction_positions,
                frame_id - 1,
            )

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        return _combine_density_data(data, self._dimension, self._num_bins)
