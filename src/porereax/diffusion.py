"""
Module for sampling diffusion.

The module provides :class:`DiffusionSampler` for diffusion sampling .
"""

import numpy as np

from porereax.meta_sampler import (
    _ATOM_SAMPLER_INIT_PARAMS,
    AtomSampler,
    _build_mol_dictionary,
    _validate_double_atoms,
)
from porereax.utils import Substitution
from porereax.regions import Region

_DIRECTION_PARAM = """
direction : str
    Direction options, depending on the dimension:

    - ("x", "y", or "z") for "Cartesian1D".
    - ("r", "p", or "d") for "Pore1D".
"""
type Dimension = Literal["Cartesian1D", "Pore1D"]


def _validate_dimension(dimension: Dimension, sampler_name: str):
    """Validate the dimension parameter."""
    valid_dimensions = {"Cartesian1D", "Pore1D",}
    if not isinstance(dimension, str) or dimension not in valid_dimensions:
        raise ValueError(f"{sampler_name} does not support dimension {dimension}")


def _validate_num_bins(num_bins: int, sampler_name: str):
    """Validate the num_bins parameter."""
    if not isinstance(num_bins, (int)) or num_bins <= 0:
        raise ValueError(
            f"{sampler_name} requires a positive integer 'num_bins' parameter."
        )



def _setup_data_structure(
    dimension: Dimension,
    direction: str,
    num_frames: int,
    num_bins: int,
    box: np.ndarray,
    sampler_name: str,
    system_properties: dict | None,
    corr_steps: int,
    sample_each_residue: bool,
):
    """
    Setup the data structure for a given dimension.

    Returns
    -------
    dict
        Data structure with initialised arrays and metadata.
    """
    print(type(num_bins), corr_steps)
    # For pore systems
    if dimension.startswith("Pore"):
        if system_properties is None:
            raise ValueError(
                f"{sampler_name} with 'Pore' dimension requires a given system"
            )
        if sample_each_residue:
            vacf_data = np.zeros((num_bins, corr_steps, 3), float)
            density = np.zeros((num_bins), int)
        else:
            vacf_data = np.zeros((num_bins, corr_steps, 1, 3), float)
            density = np.zeros((num_bins, 1), int)
        num_origins = 0
    # For box systems
    else:
        # Initialize vacf and density data
        if sample_each_residue:
            vacf_data = np.zeros((num_bins, corr_steps, 3), float)
            density = np.zeros((num_bins), int)
        else:
            vacf_data = np.zeros((num_bins, corr_steps, 1, 3), float)
            density = np.zeros((num_bins, 1), int)
        num_origins = 0

    return {
        "vacf_data": vacf_data,
        "density": density,
        "num_origins":num_origins
    }


def _record_vacf(
    data: dict,
    vel_list: np.ndarray,
    vel_pointer: int,
    bin_masks: list,
    corr_steps: int,
    sample_each_residue: bool,
    ):
    """
    Accumulate the local VACF for one time origin.

    The VACF is sampled forward and backward in time from t=0 and averaged.

    Parameters
    ----------
    data : dict
        Data for one pore/box with "vacf_data" and "density".
    vel_list : np.ndarray
        Velocity ring buffer, shape (2*corr_steps-1, num_molecules, 3).
    vel_pointer : int
        Pointer to t=0 in `vel_list`.
    bin_masks : list of np.ndarray
        One boolean mask (num_molecules,) per bin.
    corr_steps : int
        Number of correlation steps.
    sample_each_residue : bool
        If True, store the VACF per residue, otherwise summed over all
        molecules of a bin.
    """
    n_buf = vel_list.shape[0]
    forward_index = (np.arange(corr_steps) + vel_pointer) % n_buf
    backward_index = (np.arange(corr_steps)[::-1] + vel_pointer + corr_steps) % n_buf

    for bin_id, mask in enumerate(bin_masks):
        if not np.any(mask):
            continue

        # v_l(0), shape: (num_mol_in_bin, 3)
        vel0 = vel_list[vel_pointer, mask, :]
        # v(t) forward and backward, shape: (corr_steps, num_mol_in_bin, 3)
        forward_velos = vel_list[forward_index][:, mask, :]
        backward_velos = vel_list[backward_index][:, mask, :]

        vacf = (
            vel0[np.newaxis, :, :] * forward_velos
            + vel0[np.newaxis, :, :] * backward_velos
        ) / 2  # shape: (corr_steps, num_mol_in_bin, 3)

        if sample_each_residue:
            res_indices = np.where(mask)[0]
            data["vacf_data"][bin_id][:, res_indices, :] += vacf
            data["density"][bin_id, res_indices] += 1
        else:
            data["vacf_data"][bin_id, :, 0, :] += np.sum(vacf, axis=1)
            data["density"][bin_id, 0] += np.sum(mask)


def _select_vacf_molecules(
        self,
        pos_t0: np.ndarray,
        direction: int,
        pore_id,
        bin_edges: np.ndarray,
        frame: int,
    ):
        """
        Build one boolean mask per bin for the molecules at t=0.

        A molecule is used if it is inside its bin, inside the pore in
        z-direction and not inside the pore wall. For box systems (pore_id is
        None) all molecules count as "inside the pore".

        Parameters
        ----------
        pos_t0 : np.ndarray
            Molecule positions at t=0, shape (num_molecules, 3).
        direction : int
            Coordinate used for the binning.
        pore_id : str or None
            Pore identifier or None for box systems.
        bin_edges : np.ndarray
            Bin edges for this pore/box.
        frame : int
            Current frame number (only used in warnings).

        Returns
        -------
        list of np.ndarray
            One boolean mask of shape (num_molecules,) per bin.
        """
        pos = pos_t0[:, direction]

        if pore_id:
            props = self._pore_props[pore_id]
            res = self._pore_props["box"]["res"]
            z_min = res + props["focal"][2] - props["length"] / 2 + self._entry
            z_max = res + props["focal"][2] + props["length"] / 2 - self._entry
            # Molecules inside the pore in z-direction
            pore_mask = (z_min < pos_t0[:, 2]) & (pos_t0[:, 2] < z_max)
            # Molecules inside the pore wall
            in_wall_mask = pos > (props["diam"] * 1.01) / 2
        else:
            pore_mask = np.ones(pos.shape, dtype=bool)
            in_wall_mask = np.zeros(pos.shape, dtype=bool)

        n_bins = len(bin_edges) - 1
        com_bins = np.digitize(pos, bin_edges) - 1  # bin index per molecule

        # Warn about molecules that should be in a bin but are outside of all bins
        outside = pore_mask & ((com_bins < 0) | (com_bins >= n_bins))
        if np.any(outside):
            print(
                f"WARNING: {np.sum(outside)} molecules outside the defined bins "
                f"at frame {frame}"
            )
            print(
                "WARNING: Position min/max:",
                np.min(pos[pore_mask]),
                np.max(pos[pore_mask]),
            )

        valid = pore_mask & ~in_wall_mask
        return [valid & (com_bins == bin_id) for bin_id in range(n_bins)]




@Substitution(params=_ATOM_SAMPLER_INIT_PARAMS, direction=_DIRECTION_PARAM)
class DiffusionSampler(AtomSampler):
    """
    Sampler class for diffusion.

    Parameters
    ----------

    """

    def __init__(
        self,
        name_out: str,
        atoms: list,
        dimension: Dimension,
        region: Region,
        process_id: int,
        atom_lib: dict,
        masses: dict,
        num_frames: int,
        box: np.ndarray,
        system_properties: dict | None,
        num_bins: int,
        direction: str,
        conditions: dict | None = None,
        len_correration=2e-11, 
        new_time_origin=2e-13, 
        sample_step=20, 
        len_frame=1e-15,
        sample_each_residue=False
    ):
        conditions = conditions if conditions is not None else {}
        
        # Validate parameters
        _validate_dimension(dimension, "DiffusionSampler")
        _validate_num_bins(num_bins, "DiffusionSampler")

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

        self._num_bins = num_bins
        self._direction = direction
        self._conditions = conditions
        self._sample_each_residue = sample_each_residue
        self._corr_steps = int(round(len_correration/len_frame/sample_step))
        self._new_time_origin_steps = int(round(new_time_origin/len_frame/sample_step))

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
                "DiffusionSampler",
                self._system_properties,
                int(round(len_correration/len_frame/sample_step)),
                sample_each_residue,
            )

    def sample(
        self,
        frame_id: int,
        data: dict,
        molecule_mask: dict,
        molecule_bond_atoms: dict,
        bond_mask: dict,
        frame: int,
        pos_list: np.ndarray,
        pos_pointer: int,
        vel_list: np.ndarray,
        vel_pointer: int,
        bond_enum: object,
        positions_transformed: np.ndarray,
    ):
        """
        Select the molecules for the VACF at a new time origin and pass them on
        to `_record_vacf`.

        Parameters
        ----------
        data : dict
            Data dictionary containing bins for VACF diffusion.
        frame : int
            Current frame number.
        pos_list : np.ndarray
            Positions of all buffered frames, shape (corr_steps, num_molecules, 3).
        pos_pointer : int
            Pointer to the position at t=0 in `pos_list`.
        vel_list : np.ndarray
            Velocities of all buffered frames, shape (2*corr_steps-1, num_molecules, 3).
        vel_pointer : int
            Pointer to the oldest velocity in `vel_list`.
        """
        bins = self._num_bins
        direction = self._direction
        corr_steps = self._corr_steps
        new_time_origin_steps = self._new_time_origin_steps
        sample_each_residue = self._sample_each_residue

        if direction == "radial_cylindrical":
            direction = 0  # radial direction in cylindrical coordinates

        # Only sample at new time origins
        if (frame - corr_steps) % new_time_origin_steps != 0:
            return

        # Positions at t=0, shape: (num_molecules, 3)
        pos_t0 = pos_list[pos_pointer]

        # vel_pointer points to the oldest entry; shift by corr_steps-1 to reach t=0
        vel_pointer_t0 = (vel_pointer + corr_steps - 1) % vel_list.shape[0]

        # Loop over all pores or just the box
        for pore_id in self._pore.keys() if self._pore else [None]:
            if pore_id:
                data_pore = data[pore_id]
                bin_edges = bins[pore_id]
            else:
                data_pore = data
                bin_edges = bins

            bin_masks = self._select_vacf_molecules(
                pos_t0, direction, pore_id, bin_edges, frame
            )
            _record_vacf(
                data_pore,
                vel_list,
                vel_pointer_t0,
                bin_masks,
                corr_steps,
                sample_each_residue,
            )




    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        return _combine_diffusion_data(data, self._dimension, self._num_bins)

