"""
Module providing the Sample class for molecular trajectory sampling.

This module defines the Sample class, which manages the sampling of molecular
trajectories using various samplers. It supports parallel processing using
the multiprocessing module and integrates with the Ovito library for trajectory
handling. The Sample class allows users to add different samplers, configure
sampling parameters, and execute the sampling process either in parallel or
serially.
"""

import itertools
import logging
import multiprocessing as mp
import os
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from ovito.data import BondsEnumerator, DataCollection
from ovito.io import import_file
from ovito.modifiers import LoadTrajectoryModifier
from ovito.pipeline import Pipeline

from porereax.angle import AngleSampler
from porereax.bond_length import BondLengthSampler
from porereax.charge import ChargeSampler
from porereax.density import (
    BondDensitySampler,
    DensitySampler,
    Dimension,
    ReactionSampler,
)
from porereax.meta_sampler import BondSampler, FrameData, Sampler, SamplerContext
from porereax.molecule_structure import MoleculeStructureSampler
from porereax.rdf import RdfSampler
from porereax.regions import Region
from porereax.utils import StrPath, _neighbor_atoms_excluding, read_pore_yml

logger = logging.getLogger(__name__)


def _matches_bond_spec(
    neighbor_atoms: np.ndarray,
    atom_types: np.ndarray,
    specs: list[dict],
    bond_topology: np.ndarray,
    bond_enum: BondsEnumerator,
    parent_atom: int,
) -> bool:
    """
    Check whether the bonded neighbours of an atom can be matched, one-to-one,
    to a list of required nested bonding-environment specs.

    Parameters
    ----------
    neighbor_atoms : np.ndarray
        Indices of the atom's bonded neighbours (excluding the edge back to
        its own parent, if any).
    atom_types : np.ndarray
        Particle type of each atom in the current frame.
    specs : list
        `bonds_spec` list built by `_build_mol_dictionary`: one
        `{"type_ids": frozenset, "mol": mol}` entry per required neighbour.
    bond_topology : np.ndarray
        (num_bonds, 2) array of atom index pairs for the current frame.
    bond_enum : ovito.data.BondsEnumerator
        Enumerator used to look up the bonds of a given atom.
    parent_atom : int
        Index of the atom whose neighbours are being matched (becomes the
        "exclude_atom" when recursing one hop further).

    Returns
    -------
    bool
        True if some assignment of `neighbor_atoms` to `specs` satisfies
        every spec's type and (if present) its own nested bonding requirement.
    """
    if len(neighbor_atoms) != len(specs):
        return False
    for permutation in itertools.permutations(neighbor_atoms):
        if all(
            _matches_single_spec(
                neighbor, spec, atom_types, bond_topology, bond_enum, parent_atom
            )
            for neighbor, spec in zip(permutation, specs, strict=True)
        ):
            return True
    return False


def _matches_single_spec(
    neighbor: int,
    spec: dict,
    atom_types: np.ndarray,
    bond_topology: np.ndarray,
    bond_enum: BondsEnumerator,
    parent_atom: int,
) -> bool:
    """
    Check whether one bonded neighbour satisfies one required nested spec.

    Parameters
    ----------
    neighbor : int
        Index of the candidate neighbour atom.
    spec : dict
        One `{"type_ids": frozenset, "mol": mol}` entry, see `_matches_bond_spec`.
    atom_types : np.ndarray
        Particle type of each atom in the current frame.
    bond_topology : np.ndarray
        (num_bonds, 2) array of atom index pairs for the current frame.
    bond_enum : ovito.data.BondsEnumerator
        Enumerator used to look up the bonds of a given atom.
    parent_atom : int
        Index of the atom `neighbor` is bonded to in this match (excluded
        when looking up `neighbor`'s own further bonds).

    Returns
    -------
    bool
        True if `neighbor` has the required type and, if the spec requires
        it, its own further bonding environment also matches.
    """
    if atom_types[neighbor] not in spec["type_ids"]:
        return False
    mol = spec["mol"]
    if mol["bonds"] is None:
        return True
    further_atoms = _neighbor_atoms_excluding(
        neighbor, parent_atom, bond_topology, bond_enum
    )
    if list(atom_types[further_atoms]) not in mol["bonds"]:
        return False
    if mol["bonds_spec"] is not None:
        return _matches_bond_spec(
            further_atoms,
            atom_types,
            mol["bonds_spec"],
            bond_topology,
            bond_enum,
            neighbor,
        )
    return True


def _sorted_neighbor_types(
    bond_permutations: list[list[int]] | None,
) -> np.ndarray | None:
    """
    Reduce the neighbour-type permutations of a molecule to its distinct
    sorted neighbour-type combinations.

    Parameters
    ----------
    bond_permutations : list or None
        Permutations of bonded atom type IDs, see `_permutate_bonds`, or None
        for a molecule without a bonding constraint.

    Returns
    -------
    neighbor_types : np.ndarray or None
        (num_combinations, num_bonds) array of type IDs, sorted along each
        row, or None if `bond_permutations` is None. An atom matches the
        molecule if the sorted types of its neighbours equal one row.
    """
    if bond_permutations is None:
        return None
    permutations = np.array(bond_permutations, dtype=int).reshape(
        len(bond_permutations), -1
    )
    return np.unique(np.sort(permutations, axis=1), axis=0)


def _neighbor_table(
    bond_topology: np.ndarray, num_particles: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a compressed table of the bonded neighbours of every atom.

    The neighbours of atom ``i`` are ``neighbors[offsets[i]:offsets[i + 1]]``,
    in the order of their bonds in `bond_topology`, the same order as
    `_neighbor_atoms_excluding` returns them. A bond of an atom to itself
    is left out, as in `_neighbor_atoms_excluding`.

    Parameters
    ----------
    bond_topology : np.ndarray
        (num_bonds, 2) array of atom index pairs for the current frame.
    num_particles : int
        Number of atoms in the current frame.

    Returns
    -------
    neighbors : np.ndarray
        Bonded neighbour indices of all atoms, grouped by atom.
    offsets : np.ndarray
        (num_particles + 1, ) start of each atom's neighbours in `neighbors`.
    """
    pairs = bond_topology[bond_topology[:, 0] != bond_topology[:, 1]]
    atoms = pairs.ravel()
    # A stable sort keeps the neighbours of each atom in bond order
    order = np.argsort(atoms, kind="stable")
    neighbors = pairs[:, ::-1].ravel()[order]
    offsets = np.zeros(num_particles + 1, dtype=np.intp)
    np.cumsum(np.bincount(atoms, minlength=num_particles), out=offsets[1:])
    return neighbors, offsets


def _validate_atom_lib(atom_lib: dict[str, int]) -> None:
    """
    Raise if `atom_lib` is not a one-to-one dict of atom names to type IDs.
    """
    if not isinstance(atom_lib, dict):
        raise TypeError("atom_lib must be a dictionary mapping atom names to types.")
    if len(set(atom_lib.values())) != len(atom_lib):
        raise ValueError(
            "atom_lib must have a one-to-one mapping of atom names to types."
        )


def _validate_masses(masses: dict[str, float], atom_lib: dict[str, int]) -> None:
    """
    Raise if `masses` is not a dict with exactly the atom names of `atom_lib`.
    """
    if not isinstance(masses, dict):
        raise TypeError("masses must be a dictionary mapping atom names to masses.")
    if set(masses.keys()) != set(atom_lib.keys()):
        raise ValueError("masses keys must match atom_lib keys.")


def _load_pipeline(trajectory_file: StrPath, bond_file: StrPath | None) -> Pipeline:
    """
    Create an OVITO pipeline for a LAMMPS trajectory and an optional bond file.

    Parameters
    ----------
    trajectory_file : str or os.PathLike
        Path to the trajectory file.
    bond_file : str or os.PathLike or None
        Path to the ReaxFF bond file, loaded on top of the trajectory.

    Returns
    -------
    pipeline : ovito.pipeline.Pipeline
        Pipeline yielding particles and bonds for every frame.
    """
    if not os.path.isfile(trajectory_file):
        raise FileNotFoundError(f"Trajectory file '{trajectory_file}' not found.")
    # Sort by particle ID so that index i is the same atom in every frame
    pipeline = import_file(trajectory_file, sort_particles=True)
    if bond_file:
        if not os.path.isfile(bond_file):
            raise FileNotFoundError(f"Bond file '{bond_file}' not found.")
        bond_modifier = LoadTrajectoryModifier()
        bond_modifier.source.load(bond_file)
        pipeline.modifiers.append(bond_modifier)
    return pipeline


def _validate_trajectory(frame: DataCollection, atom_lib: dict[str, int]) -> None:
    """
    Raise if `frame` has no particles, no bonds, or atom types missing from
    `atom_lib`.

    Parameters
    ----------
    frame : ovito.data.DataCollection
        A computed frame of the trajectory, usually the first one.
    atom_lib : dict
        Library mapping atom names to types.
    """
    if frame.particles.count == 0:
        raise ValueError("No particles found in the trajectory file.")
    if frame.particles.bonds is None:
        raise ValueError(
            "No bonds found. Ensure bond_file is provided or the "
            "trajectory contains bond data."
        )
    type_set = {int(t) for t in np.asarray(frame.particles.particle_types)}
    atom_type_set = set(atom_lib.values())
    if not type_set <= atom_type_set:
        raise ValueError(
            f"Atom types in trajectory {sorted(type_set)} do not match "
            f"those in atom_lib {sorted(atom_type_set)}. Types missing "
            f"from atom_lib: {sorted(type_set - atom_type_set)}."
        )


def _select_frames(start_end_nthframe: tuple[int, int, int], num_frames: int) -> range:
    """
    Validate `(start, end, nth)` against the trajectory length and return the
    indices of the frames to sample. An `end` of -1 means the last frame.

    Parameters
    ----------
    start_end_nthframe : tuple
        Tuple (start_frame, end_frame, nth_frame) as given by the user.
    num_frames : int
        Total number of frames in the trajectory.

    Returns
    -------
    frames : range
        Frame indices to sample.
    """
    start, end, nth = start_end_nthframe
    last = num_frames - 1 if end == -1 else end
    if not 0 <= start <= last < num_frames or nth < 1:
        raise ValueError(
            f"Invalid start_end frame range. The trajectory has {num_frames} "
            f"frames and the provided range is {tuple(start_end_nthframe)}."
        )
    return range(start, last + 1, nth)


def _resolve_num_cores(num_cores: int, num_frames: int) -> int:
    """
    Return how many worker processes to use: the requested `num_cores` if it
    fits, otherwise the maximum available (respecting cluster job limits and
    never more than one process per frame).

    Parameters
    ----------
    num_cores : int
        Requested number of cores, 0 for the maximum available.
    num_frames : int
        Number of frames to sample.
    """
    cluster_tasks = (
        os.getenv("SLURM_NTASKS")
        or os.getenv("PBS_NP")
        or os.getenv("LSB_DJOB_NUMPROC")
        or os.getenv("NSLOTS")
    )
    if cluster_tasks:
        max_cores = min(mp.cpu_count(), int(cluster_tasks), num_frames)
    else:
        max_cores = min(mp.cpu_count() - 1, num_frames)
    return num_cores if num_cores and num_cores <= max_cores else max_cores


class Sample:
    """
    Class to manage sampling of molecular trajectories.

    A ``Sample`` object loads a LAMMPS trajectory (``.lammpstrj``) and the
    matching bond file (``.bonds``), registers one or more samplers with the
    ``add_*_sampling`` methods and runs them over all frames with
    :meth:`sample`. Each sampler writes its result to ``<name_out>.obj``,
    which can be loaded with :func:`porereax.get_data` or plotted with
    :func:`porereax.plot_data`.

    Progress is reported via the ``porereax.sample`` logger; call
    ``logging.basicConfig(level=logging.INFO)`` to see it.

    Example
    -------
    >>> sampler = Sample(atom_lib, atom_masses, "run_0.lammpstrj", "run_0.bonds")
    >>> sampler.add_molecule_structure_sampling("molecule_structure")
    >>> sampler.sample()
    """

    def __init__(
        self,
        atom_lib: dict[str, int],
        masses: dict[str, float],
        trajectory_file: StrPath,
        bond_file: StrPath | None = None,
        system: StrPath | None = None,
        start_end_nthframe: tuple[int, int, int] = (0, -1, 1),
    ) -> None:
        """
        Initialise Sample instance.

        Parameters
        ----------
        atom_lib : dict
            Library mapping atom names to types.
        masses : dict
            Dictionary mapping atom names to their masses.
        trajectory_file : str or os.PathLike
            Path to the trajectory file.
        bond_file : str or os.PathLike, optional
            Path to the bond file.
        system : str or os.PathLike, optional
            Path to a pore YAML file describing the system geometry. Required
            for the 'Pore1D' and 'Pore2D' density dimensions.
        start_end_nthframe : tuple, optional
            Tuple specifying (start_frame, end_frame, nth_frame) for sampling.
        """
        _validate_atom_lib(atom_lib)
        _validate_masses(masses, atom_lib)
        self.trajectory_file = os.path.abspath(trajectory_file)
        self.bond_file = os.path.abspath(bond_file) if bond_file else None
        pipeline = _load_pipeline(self.trajectory_file, self.bond_file)
        first_frame = pipeline.compute(0)
        _validate_trajectory(first_frame, atom_lib)

        assert pipeline.source is not None
        num_frames = pipeline.source.num_frames
        logger.info(
            f"Trajectory has {first_frame.particles.count} particles and "
            f"{num_frames} frames."
        )

        self.name_to_type = atom_lib
        self.type_to_name = {v: k for k, v in atom_lib.items()}
        self.masses = masses
        self.frames: Sequence[int] = _select_frames(start_end_nthframe, num_frames)
        self.num_particles = first_frame.particles.count
        self.box = np.diagonal(np.asarray(first_frame.cell))
        self.system_properties = read_pore_yml(system) if system else None

        # (SamplerClass, constructor kwargs) per add_*_sampling call
        self.sampler_inputs: list[tuple[type[Sampler], dict]] = []
        self.samplers: list[Sampler] = []
        self.molecules: dict[str, dict] = {}
        self.bonds: dict[str, dict] = {}

    # --------------------------- Add Sampler Methods ---------------------------
    def add_molecule_structure_sampling(
        self, name_out: str, region: Region = "Box", steps: int = 1
    ) -> None:
        """
        Add sampling for molecule structures to analyse the bonding of atoms
        and identify substructures.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        steps : int, optional
            Number of bonding "steps" from the central atom to search for. Default
            is 1 (only directly bonded neighbours, e.g. "O(Si+Si)"). Step 2 would
            include information about the Si neighbours' in that example, e.g.
            "O(Si(O+O+O)+Si(O+O+O))", and so on for larger values.
        """
        dimension = "MoleculeStructure"
        inputs = {
            "name_out": name_out,
            "dimension": dimension,
            "region": region,
            "steps": steps,
        }
        self.sampler_inputs.append((MoleculeStructureSampler, inputs))

    def add_charge_sampling(
        self,
        name_out: str,
        atoms: list[dict],
        region: Region = "Box",
        range: tuple[float, float] = (-2.0, 2.0),
    ) -> None:
        """
        Add sampling for charge distribution of the central atom in the
        specified atom structures.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        atoms : list
            List of atom structures to sample. Each atom structure is defined
            as a dictionary in the format: {"atom": "a", "bonds": [b, b, c,
            ...]}, where a is the central atom and b, c, ... are the bonded
            atoms. With a, b, c being atom identifiers. The order of atoms in
            the "bonds" list does not matter. The "bonds" list can be empty
            to indicate that the atom is not bonded to any other atoms. If
            the dictionary does not contain the "bonds" key, every atom of
            type a will be sampled regardless of its bonding environment.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        range : tuple, optional
            Range (min, max) in e for which to compute the histogram. Default
            is (-2.0, 2.0).
        """
        dimension = "Histogram"
        inputs = {
            "name_out": name_out,
            "atoms": atoms,
            "dimension": dimension,
            "region": region,
            "range": range,
        }
        self.sampler_inputs.append((ChargeSampler, inputs))

    def add_density_sampling(
        self,
        name_out: str,
        atoms: list[dict],
        dimension: Dimension,
        region: Region = "Box",
        num_bins: int = 200,
        direction: str = "z",
        conditions: dict | None = None,
    ) -> None:
        """
        Add sampling for time or position density distribution of the
        specified atom structures. For positional sampling the position of
        the central atom is used.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        atoms : list
            List of atom structures to sample. Each atom structure is defined
            as a dictionary in the format: {"atom": "a", "bonds": [b, b, c,
            ...]}, where a is the central atom and b, c, ... are the bonded
            atoms. With a, b, c being atom identifiers. The order of atoms in
            the "bonds" list does not matter. The "bonds" list can be empty
            to indicate that the atom is not bonded to any other atoms. If
            the dictionary does not contain the "bonds" key, every atom of
            type a will be sampled regardless of its bonding environment.
        dimension : str
            Sampling dimension. Supported: "Time", "Cartesian1D", "Cartesian2D",
            "Pore1D", "Pore2D".

            - "Time": Samples the amount of atom structures over time.
            - "Cartesian1D": Samples the amount of atom structures along a
              specified direction (x, y, or z) in the simulation box.
            - "Cartesian2D": Samples the amount of atom structures in a 2D
              plane (xy, xz, or yz) in the simulation box.
            - "Pore1D"/"Pore2D": Same as "Cartesian1D"/"Cartesian2D", but in
              pore-relative coordinates (r, phi, d). Requires `Sample(...,
              system=...)` to be given a cylindrical pore YAML.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for position sampling. Not used for time sampling.
        direction : str, optional
            Direction along which to sample. Options depending on the dimension:

            - For "Cartesian1D": use ("x", "y", or "z").
            - For "Cartesian2D": use ("xy", "xz", or "yz").
            - For "Pore1D": use ("r", "p", or "d") for radial distance,
              azimuthal angle, or distance from the nearest pore mouth.
            - For "Pore2D": use ("rp", "rz", or "pz").
        conditions : dict, optional
            Dictionary of conditions to filter atoms during sampling.
            Supported conditions:

            - "Charge": tuple (min_charge, max_charge) to filter atoms by
              charge.
            - "Angle": tuple (min_angle, max_angle) to filter atoms by angle
              formed with bonded atoms.
        """
        inputs = {
            "name_out": name_out,
            "atoms": atoms,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "direction": direction,
            "conditions": conditions if conditions is not None else {},
        }
        self.sampler_inputs.append((DensitySampler, inputs))

    def add_angle_sampling(
        self,
        name_out: str,
        atoms: list[dict],
        region: Region = "Box",
        num_bins: int = 180,
        angle: str = "all",
    ) -> None:
        """
        Add sampling for angle distribution of the specified atom structures.
        The angle is defined by the central atom and its bonded atoms.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        atoms : list
            List of atom structures to sample. Each atom structure is defined
            as a dictionary in the format: {"atom": "a", "bonds": [b, b, c,
            ...]}, where a is the central atom and b, c, ... are the bonded
            atoms. With a, b, c being atom identifiers. The order of atoms in
            the "bonds" list does not matter. The "bonds" list can be empty
            to indicate that the atom is not bonded to any other atoms. If
            the dictionary does not contain the "bonds" key, every atom of
            type a will be sampled regardless of its bonding environment.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for the histogram. Default is 180.
        angle : str, optional
            Angle of interested atoms. Supported: "all", "a-b-c"

            - "all": Samples all angles formed by the central atom and all of
              its bonded atoms.
            - "a-b-c": Samples only the angle formed by the central atom (b)
              and two specific bonded atoms (a and c), regardless of other
              bonded atoms d, ... With a, b, c being atom identifiers.
        """
        dimension = "Histogram"
        inputs = {
            "name_out": name_out,
            "atoms": atoms,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "angle": angle,
        }
        self.sampler_inputs.append((AngleSampler, inputs))

    def add_bond_density_sampling(
        self,
        name_out: str,
        bonds: list[dict],
        dimension: Dimension,
        region: Region = "Box",
        num_bins: int = 200,
        direction: str = "z",
        conditions: dict | None = None,
    ) -> None:
        """
        Add sampling for time or position density distribution of the
        specified bonds. For positional sampling the position of the bond
        center is used.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        bonds : list
            List of bonds to sample. Each bond is defined as a dictionary in
            the format: {"bond": "a-b", "bonds_A": [c, ...], "bonds_B": [d,
            ...]}, where a and b are the bonded atoms, and c, d, ... are the
            atoms bonded to A and B, respectively. With a, b, c, d being atom
            identifiers. Atom b/a does not need to be added to the
            "bonds_A"/"bonds_B" list. The order of atoms in the "bonds_A" and
            "bonds_B" lists does not matter. The "bonds_A" and "bonds_B"
            lists can be empty to indicate that the atoms a and b are not
            bonded to any other atoms. If the dictionary does not contain the
            "bonds_A" or "bonds_B" keys, every bond of type a-b will be
            sampled regardless of its bonding environment.
        dimension : str
            Sampling dimension. Supported: "Time", "Cartesian1D", "Cartesian2D",
            "Pore1D", "Pore2D".

            - "Time": Samples the amount of the specified bonds over time.
            - "Cartesian1D": Samples the amount of the specified bonds along
              a specified direction (x, y, or z) in the simulation box.
            - "Cartesian2D": Samples the amount of the specified bonds in a
              2D plane (xy, xz, or yz) in the simulation box.
            - "Pore1D"/"Pore2D": Same as "Cartesian1D"/"Cartesian2D", but in
              pore-relative coordinates (r, phi, d), using the bond midpoint.
              Requires `Sample(..., system=...)` to be given a cylindrical
              pore YAML.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for position sampling. Not used for time sampling.
        direction : str, optional
            Direction along which to sample. Options depending on the dimension:

            - For "Cartesian1D": use ("x", "y", or "z").
            - For "Cartesian2D": use ("xy", "xz", or "yz").
            - For "Pore1D": use ("r", "p", or "d") for radial distance,
              azimuthal angle, or distance from the nearest pore mouth.
            - For "Pore2D": use ("rp", "rz", or "pz").
        conditions : dict, optional
            Dictionary of conditions to filter bonds during sampling.
            Supported conditions:

            - "Bond Length": tuple (min_len, max_len) to filter bonds by bond length.
        """
        inputs = {
            "name_out": name_out,
            "bonds": bonds,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "direction": direction,
            "conditions": conditions if conditions is not None else {},
        }
        self.sampler_inputs.append((BondDensitySampler, inputs))

    def add_bond_length_sampling(
        self,
        name_out: str,
        bonds: list[dict],
        dimension: Literal["Bond Length", "Bond Order"] = "Bond Length",
        region: Region = "Box",
        num_bins: int = 200,
        range: tuple[float, float] = (0.0, 3.0),
    ) -> None:
        """
        Add sampling for bond length or bond order distribution of the specified bonds.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        bonds : list
            List of bonds to sample. Each bond is defined as a dictionary in
            the format: {"bond": "a-b", "bonds_A": [c, ...], "bonds_B": [d,
            ...]}, where a and b are the bonded atoms, and c, d, ... are the
            atoms bonded to A and B, respectively. With a, b, c, d being atom
            identifiers. Atom b/a does not need to be added to the
            "bonds_A"/"bonds_B" list. The order of atoms in the "bonds_A" and
            "bonds_B" lists does not matter. The "bonds_A" and "bonds_B"
            lists can be empty to indicate that the atoms a and b are not
            bonded to any other atoms. If the dictionary does not contain the
            "bonds_A" or "bonds_B" keys, every bond of type a-b will be
            sampled regardless of its bonding environment.
        dimension : str
            Sampling dimension. Supported: "Bond Length" and "Bond Order"
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for the histogram. Default is 200.
        range : tuple, optional
            Range (min, max) for which to compute the histogram. Default is
            (0.0, 3.0).

            - For "Bond Length": range is in Angstroms.
            - For "Bond Order": range is in bond order units defined by the
              ReaxFF force field.
        """
        inputs = {
            "name_out": name_out,
            "bonds": bonds,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "range": range,
        }
        self.sampler_inputs.append((BondLengthSampler, inputs))

    def add_rdf_sampling(
        self,
        name_out: str,
        pairs: list[tuple[dict, dict]],
        region: Region = "Box",
        num_bins: int = 200,
        r_max: float = 7.0,
    ) -> None:
        """
        Add sampling for radial distribution function (RDF) of the specified atom pairs.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        pairs : list
            List of atom pairs to sample. Each pair is defined as a tuple of
            two dictionaries in the format: ({"atom": "a", "bonds": [...]},
            {"atom": "b", "bonds": [...]}) where a and b are atom
            identifiers, and bonds are lists of atom identifiers that atoms a
            and b are bonded to, respectively. Each dictionary works the same
            way as other samplers, with `atoms` as a parameter.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for the histogram. Default is 200.
        r_max : float, optional
            Maximum distance in Angstroms for which to compute the
            histogram. Default is 7.0.
            Be aware that the maximum distance significantly affects the
            computation time.
        """
        dimension = "Histogram"
        inputs = {
            "name_out": name_out,
            "pairs": pairs,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "r_max": r_max,
        }
        self.sampler_inputs.append((RdfSampler, inputs))

    def add_reaction_sampling(
        self,
        name_out: str,
        reactions: list[tuple[dict | None, dict | None]],
        dimension: Dimension,
        region: Region = "Box",
        num_bins: int = 200,
        direction: str = "z",
        position: Literal["center", "reactant", "product"] = "center",
    ) -> None:
        """
        Add sampling for reaction events of the specified reactions.

        Parameters
        ----------
        name_out : str
            Name of the output directory and object file of the sampler data
        reactions : list
            List of reactions to sample. Each reaction is defined as a tuple
            of two dictionaries in the format: ({"atom": "a", "bonds": [...]},
            {"atom": "b", "bonds": [...]}) where a and b are atom
            identifiers, and bonds are lists of atom identifiers that atoms a
            and b are bonded to, respectively. Each dictionary works the same
            way as other samplers, with `atoms` as a parameter.
        dimension : str
            Sampling dimension. Supported: "Time", "Cartesian1D", "Cartesian2D",
            "Pore1D", "Pore2D".

            - "Time": Samples the amount of the specified reactions over time.
            - "Cartesian1D": Samples the amount of the specified reactions
              along a specified direction (x, y, or z) in the simulation box.
            - "Cartesian2D": Samples the amount of the specified reactions in
              a 2D plane (xy, xz, or yz) in the simulation box.
            - "Pore1D"/"Pore2D": Same as "Cartesian1D"/"Cartesian2D", but in
              pore-relative coordinates (r, phi, d). Requires `Sample(...,
              system=...)` to be given a cylindrical pore YAML.
        region : Region, optional
            Region of the box to sample. Supported: "Box", "Reservoir", "Pore",
            "Wall", or a user-defined function that takes atom positions
            (N, 3) as input and returns a boolean mask (N,).
        num_bins : int, optional
            Number of bins for position sampling. Default is 200.
        direction : str, optional
            Direction along which to sample. Options depending on the dimension:

            - For "Cartesian1D": use ("x", "y", or "z").
            - For "Cartesian2D": use ("xy", "xz", or "yz").
            - For "Pore1D": use ("r", "p", or "d") for radial distance,
              azimuthal angle, or distance from the nearest pore mouth.
            - For "Pore2D": use ("rp", "rz", or "pz").
        position : str, optional
            Position of the reaction event to sample. Supported: "center",
            "reactant", "product"

            - "center": Samples the position of the reaction event at the
              center between the reactant and product atoms.
            - "reactant": Samples the position of the reaction event at the
              position of the reactant atoms.
            - "product": Samples the position of the reaction event at the
              position of the product atoms.
        """
        inputs = {
            "name_out": name_out,
            "reactions": reactions,
            "dimension": dimension,
            "region": region,
            "num_bins": num_bins,
            "direction": direction,
            "position": position,
        }
        self.sampler_inputs.append((ReactionSampler, inputs))

    def _init_samplers(self, process_id: int, chunk: range | None = None) -> None:
        """
        Create one instance of every registered sampler and collect the
        molecules and bonds they need identified in each frame.

        Replaces any samplers created before.

        Parameters
        ----------
        process_id : int
            Process ID the samplers write their partial results for, -1 for
            the main process.
        chunk : range, optional
            Positions in `self.frames` the samplers will sample. Default is
            all frames.
        """
        if chunk is None:
            chunk = range(len(self.frames))
        context = SamplerContext(
            process_id=process_id,
            atom_lib=self.name_to_type,
            masses=self.masses,
            num_frames=len(chunk),
            num_previous_frames=chunk.start,
            box=self.box,
            system_properties=self.system_properties,
        )
        self.samplers = []
        self.molecules = {}
        self.bonds = {}
        for SamplerClass, inputs in self.sampler_inputs:
            sampler = SamplerClass(**inputs, context=context)
            if isinstance(sampler, BondSampler):
                self.bonds.update(sampler.get_bonds())
            self.molecules.update(sampler.get_mols())
            self.samplers.append(sampler)

    def __getstate__(self) -> dict[str, Any]:
        """
        Return the state pickled for worker processes.

        Sampler instances are left out: they can hold unpicklable region
        closures, and every worker creates its own anyway.
        """
        state = self.__dict__.copy()
        for runtime_attribute in ("samplers", "molecules", "bonds"):
            del state[runtime_attribute]
        return state

    def sample(self, is_parallel: bool = True, num_cores: int = 0) -> None:
        """
        Execute the sampling process.

        In parallel mode, the calling script must protect its entry point
        with ``if __name__ == "__main__":``, as the worker processes import it.

        Parameters
        ----------
        is_parallel : bool, optional
            Whether to use parallel processing.
        num_cores : int, optional
            Number of CPU cores to use for parallel processing.
        """
        num_cores = (
            _resolve_num_cores(num_cores, len(self.frames)) if is_parallel else 1
        )

        # Run initialisation of samplers in the main process to catch any
        # potential issues before spawning subprocesses
        self._init_samplers(process_id=-1)

        if num_cores > 1:
            # One consecutive chunk of selection_index for each worker
            chunks = [
                range(selection_index[0], selection_index[-1] + 1)
                for selection_index in np.array_split(
                    range(len(self.frames)), num_cores
                )
            ]
            for process_id, chunk in enumerate(chunks):
                logger.info(
                    f"Process {process_id}: frames {self.frames[chunk.start]} "
                    f"to {self.frames[chunk.stop - 1]}"
                )
            logger.info(f"Starting parallel sampling with {num_cores} cores...")
            # "spawn" starts every worker as a fresh interpreter, so an OVITO
            # module already imported here cannot deadlock it (as it would
            # with "fork" or "forkserver"). Workers inherit the environment
            # before they import OVITO, so each one runs it single-threaded.
            os.environ["OVITO_THREAD_COUNT"] = "1"
            with mp.get_context("spawn").Pool(num_cores) as pool:
                pool.starmap(self._sample_chunk, enumerate(chunks))
            logger.info("Parallel sampling completed.")
        else:
            logger.info("Starting serial sampling...")
            self._sample_frames(range(len(self.frames)))
            logger.info("Serial sampling completed.")

        # Combine the results from all processes
        for sampler in self.samplers:
            sampler.join_samplers(num_cores=num_cores)

    def _sample_chunk(self, process_id: int, chunk: range) -> None:
        """
        Sample a chunk of the frames in a worker process with samplers of its own.

        Runs on the worker's unpickled copy of this instance.

        Parameters
        ----------
        process_id : int
            Process ID the samplers write their partial results for.
        chunk : range
            Indices in `self.frames` assigned to this worker.
        """
        self._init_samplers(process_id, chunk)
        self._sample_frames(chunk)

    def _group_molecules_by_atom_type(
        self,
    ) -> dict[int, list[tuple[str, np.ndarray | None, list[dict] | None]]]:
        """
        Group registered molecule identifiers by their central atom type.

        Within each atom type, molecules are sorted so that an unconstrained
        registration (no "bonds" constraint) comes first, followed by the
        others in increasing order of how many bonded neighbours they require.
        This ordering lets `_identify_molecules` short-circuit cheaply for
        atom types that don't distinguish molecules by bonding environment.

        Returns
        -------
        molecules_per_atom_type : dict
            Mapping atom_type -> list of (identifier, neighbor_types,
            bonds_spec) triples, where neighbor_types is None for an
            unconstrained molecule or the allowed neighbour types otherwise
            (see `_sorted_neighbor_types`), and bonds_spec is None unless the
            molecule also requires a bonding environment on one or more of
            its neighbours (see `_build_mol_dictionary`). Atom types with no
            registered molecule are omitted.
            Example (single atom type): [('O', None, None),
            ('O()', array([], shape=(1, 0)), None),
            ('O(H+H)', array([[1, 1]]), None), ('O(H+Si)', array([[1, 2]]), None)]
        """
        molecules_per_atom_type = {}
        for atom_type in self.type_to_name:
            candidates = [
                (
                    identifier,
                    _sorted_neighbor_types(info["bonds"]),
                    info["bonds_spec"],
                )
                for identifier, info in self.molecules.items()
                if info["atom"] == atom_type
            ]
            if not candidates:
                continue
            candidates.sort(key=lambda c: c[1].shape[1] if c[1] is not None else -1)
            molecules_per_atom_type[atom_type] = candidates
        return molecules_per_atom_type

    def _init_molecule_arrays(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Allocate the per-molecule arrays that are reused (and reset every frame)
        while identifying molecules.

        Returns
        -------
        molecule_mask : dict
            Mask indicating, for each molecule identifier, which atoms belong to it.
            Shape: (num_particles, ), dtype: bool.
        molecule_bond_atoms : dict
            For each molecule identifier, the indices of the atoms it is bonded to.
            Shape: (num_particles, num_bonds_per_molecule), dtype: int.
        """
        molecule_mask = {}
        molecule_bond_atoms = {}
        for identifier, info in self.molecules.items():
            molecule_mask[identifier] = np.zeros(self.num_particles, dtype=bool)
            num_bonds = len(info["bonds"][0]) if info["bonds"] is not None else 0
            molecule_bond_atoms[identifier] = np.zeros(
                (self.num_particles, num_bonds), dtype=int
            )
        return molecule_mask, molecule_bond_atoms

    def _identify_molecules(
        self,
        molecule_mask: dict[str, np.ndarray],
        molecule_bond_atoms: dict[str, np.ndarray],
        atom_types: np.ndarray,
        bond_topology: np.ndarray,
        bond_enum: BondsEnumerator,
    ) -> None:
        """
        Update molecule_mask and molecule_bond_atoms in place for the current frame.

        Parameters
        ----------
        molecule_mask : dict
            Per-molecule atom mask to update, as allocated by `_init_molecule_arrays`.
        molecule_bond_atoms : dict
            Per-molecule bonded-atom indices to update, as allocated by
            `_init_molecule_arrays`.
        atom_types : np.ndarray
            Particle type of each atom in the current frame.
        bond_topology : np.ndarray
            (num_bonds, 2) array of atom index pairs for the current frame.
        bond_enum : ovito.data.BondsEnumerator
            Enumerator used to look up the bonds of a given atom.
        """
        for identifier in molecule_mask:
            molecule_mask[identifier][:] = False
            molecule_bond_atoms[identifier][:] = 0

        neighbors = offsets = None
        for atom_type, candidates in self._molecules_per_atom_type.items():
            atoms = np.where(atom_types == atom_type)[0]

            # Sorting guarantees an unconstrained molecule, if registered, comes first.
            unconstrained_identifier, neighbor_types, _ = candidates[0]
            if neighbor_types is None:
                molecule_mask[unconstrained_identifier][atoms] = True
                if len(candidates) == 1:
                    continue

            # Remaining candidates require a specific set of bonded neighbour types.
            if neighbors is None or offsets is None:
                neighbors, offsets = _neighbor_table(bond_topology, len(atom_types))
            num_neighbors = offsets[atoms + 1] - offsets[atoms]
            for identifier, neighbor_types, bonds_spec in candidates:
                if neighbor_types is None:
                    continue
                num_bonds = neighbor_types.shape[1]
                matched = atoms[num_neighbors == num_bonds]
                other_atoms = neighbors[offsets[matched, None] + np.arange(num_bonds)]
                other_types = np.sort(atom_types[other_atoms], axis=1)
                is_match = (
                    (other_types[:, None, :] == neighbor_types).all(axis=2).any(axis=1)
                )
                matched, other_atoms = matched[is_match], other_atoms[is_match]
                if bonds_spec is not None:
                    is_match = np.array(
                        [
                            _matches_bond_spec(
                                atom_other_atoms,
                                atom_types,
                                bonds_spec,
                                bond_topology,
                                bond_enum,
                                atom,
                            )
                            for atom, atom_other_atoms in zip(
                                matched, other_atoms, strict=True
                            )
                        ],
                        dtype=bool,
                    )
                    matched, other_atoms = matched[is_match], other_atoms[is_match]
                molecule_mask[identifier][matched] = True
                molecule_bond_atoms[identifier][matched] = other_atoms

    def _identify_bonds(
        self,
        bond_mask: dict[str, np.ndarray],
        bond_topology: np.ndarray,
        atom_types: np.ndarray,
        molecule_mask: dict[str, np.ndarray],
    ) -> None:
        """
        Rebuild bond_mask in place for the current frame.

        A bond matches a registered bond identifier if its endpoint types match
        (in either order) and its endpoint atoms belong to the corresponding
        registered molecules.

        Parameters
        ----------
        bond_mask : dict
            Mask indicating, for each bond identifier, which bonds in the current
            frame belong to it. Populated in place. Shape: (num_bonds, ), dtype: bool.
        bond_topology : np.ndarray
            (num_bonds, 2) array of atom index pairs for the current frame.
        atom_types : np.ndarray
            Particle type of each atom in the current frame.
        molecule_mask : dict
            Per-molecule atom mask, as produced by `_identify_molecules`.
        """
        if not self.bonds:
            return
        atoms_a, atoms_b = bond_topology[:, 0], bond_topology[:, 1]
        types_a, types_b = atom_types[atoms_a], atom_types[atoms_b]
        for identifier, bond_info in self.bonds.items():
            type_A, type_B = bond_info["bond"]
            in_A = molecule_mask[bond_info["mol_A"]]
            in_B = molecule_mask[bond_info["mol_B"]]
            # Match the bond type in either order. A bond that matches in
            # stored order is not also tried reversed (only matters if
            # type_A == type_B).
            forward = (types_a == type_A) & (types_b == type_B)
            reverse = ~forward & (types_a == type_B) & (types_b == type_A)
            # Check if the atoms belong to the corresponding registered molecules
            bond_mask[identifier] = (forward & in_A[atoms_a] & in_B[atoms_b]) | (
                reverse & in_A[atoms_b] & in_B[atoms_a]
            )

    def _sample_frames(self, chunk: range) -> None:
        """
        Run every sampler over a chunk of the frames and save each sampler's
        result.

        Parameters
        ----------
        chunk : range
            Positions in `self.frames` to sample.
        """
        pipeline = _load_pipeline(self.trajectory_file, self.bond_file)
        # Collect the maximum lookback of all samplers to where to start sampling.
        max_lookback = max((sampler.lookback for sampler in self.samplers), default=0)
        first_selection_index = max(chunk.start - max_lookback, 0)

        # Initialize molecule and bond data structures
        self._molecules_per_atom_type = self._group_molecules_by_atom_type()
        molecule_mask, molecule_bond_atoms = self._init_molecule_arrays()
        bond_mask: dict[str, np.ndarray] = {}

        # Loop over frames
        for frame_id, selection_index in enumerate(
            range(first_selection_index, chunk.stop),
            start=first_selection_index - chunk.start,
        ):
            frame_idx = self.frames[selection_index]  # frame in the trajectory
            logger.debug(f"Processing frame {frame_idx}...")
            frame = pipeline.compute(frame_idx)
            atom_types = np.asarray(frame.particles.particle_types)
            bond_topology = np.asarray(frame.particles.bonds.topology)
            bond_enum = BondsEnumerator(frame.particles.bonds)

            # Identify molecules and bonds in the current frame
            # Build molecule_mask and molecule_bond_atoms in place
            self._identify_molecules(
                molecule_mask,
                molecule_bond_atoms,
                atom_types,
                bond_topology,
                bond_enum,
            )
            # Build bond_mask in place
            self._identify_bonds(bond_mask, bond_topology, atom_types, molecule_mask)

            # Sampling
            data = FrameData(
                frame_id=frame_id,
                frame=frame,
                bond_enum=bond_enum,
                molecule_mask=molecule_mask,
                molecule_bond_atoms=molecule_bond_atoms,
                bond_mask=bond_mask,
                system_properties=self.system_properties,
            )
            for sampler in self.samplers:
                if frame_id >= 0:
                    sampler.sample(data)
                elif frame_id >= -sampler.lookback:
                    sampler.warm_up(data)

        for sampler in self.samplers:
            sampler.save_object()
