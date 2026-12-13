"""
Module providing utility functions for the PoreReax package.

This module includes functions for saving and loading Python objects using
pickle, loading YAML configuration files, and common mathematical operations
such as the minimum-image convention.
"""

import os
import pickle
import re
from typing import Any

import numpy as np
import yaml
from ovito.data import BondsEnumerator

# Anything accepted as a file system path.
type StrPath = str | os.PathLike[str]


def save_object(obj: Any, filename: StrPath) -> None:
    """
    Save a Python object to a file using pickle.

    Parameters
    ----------
    obj : any
        The Python object to be saved.
    filename : str or os.PathLike
        The path to the file where the object will be saved.
    """
    with open(filename, "wb") as f:
        pickle.dump(obj, f)


def load_object(file_path: StrPath) -> Any:
    """
    Load a Python object from a file using pickle.

    Parameters
    ----------
    file_path : str or os.PathLike
        The path to the file from which the object will be loaded.

    Returns
    -------
    any
        The loaded Python object.
    """
    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    with open(file_path, "rb") as f:
        return pickle.load(f)


def load_yaml(file_path: StrPath) -> dict:
    """
    Load a YAML file and return its contents as a dictionary.

    Parameters
    ----------
    file_path : str or os.PathLike
        The path to the YAML file.

    Returns
    -------
    dict
        The contents of the YAML file as a dictionary.
    """
    file_path = os.path.abspath(file_path)
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"The file {file_path} does not exist.")
    with open(file_path) as f:
        data = yaml.safe_load(f)
    return data


def min_image_convention(vec: np.ndarray, box: np.ndarray) -> np.ndarray:
    """
    Apply the minimal image convention to a vector given the simulation box dimensions.

    Parameters
    ----------
    vec : np.ndarray
        The input vector (shape: (N, 3)).
    box : np.ndarray
        The simulation box dimensions (shape: (3,)).

    Returns
    -------
    np.ndarray
        The vector adjusted by the minimal image convention (shape: (N, 3)).
    """
    return vec - box * np.round(vec / box)


def min_image_midpoint(
    vec1: np.ndarray, vec2: np.ndarray, box: np.ndarray
) -> np.ndarray:
    """
    Calculate the midpoint between two vectors considering the minimal image convention.

    Parameters
    ----------
    vec1 : np.ndarray
        The first vector (shape: (N, 3)).
    vec2 : np.ndarray
        The second vector (shape: (N, 3)).
    box : np.ndarray
        The simulation box dimensions (shape: (3,)).

    Returns
    -------
    np.ndarray
        The midpoint vector adjusted by the minimal image convention (shape: (N, 3)).
    """
    dist = vec2 - vec1
    dist = min_image_convention(dist, box)
    midpoint = vec1 + 0.5 * dist
    midpoint %= box
    return midpoint


def transform_positions(
    positions: np.ndarray, system_properties: dict | None
) -> np.ndarray:
    """
    Transform Cartesian positions to the coordinates of the pore.

    Parameters
    ----------
    positions : np.ndarray
        Cartesian positions (shape: (N, 3)).
    system_properties : dict or None
        Pore properties, see :func:`read_pore_yml`.

    Returns
    -------
    np.ndarray
        For a cylindrical pore the columns r, phi, z and d, the signed distance
        from the nearest pore mouth (shape: (N, 4)). Without a pore the
        unchanged positions.
    """
    if system_properties and system_properties["type"] == "cylinder":
        # Coordinate transformation to cylindrical coordinates (r, phi, z)
        center = system_properties["center"]
        shifted_positions = positions[:, :2] - center[:2]
        r = np.linalg.norm(shifted_positions, axis=1)
        phi = np.arctan2(shifted_positions[:, 1], shifted_positions[:, 0])
        z = positions[:, 2]
        # For reservoir region calculate the distance from the wall
        pore_range = system_properties["range"]
        left_wall = pore_range[0]
        right_wall = pore_range[1]
        d = (
            np.minimum(np.abs(z - left_wall), np.abs(z - right_wall))
            * np.sign(z - left_wall)
            * np.sign(z - right_wall)
        )
        return np.column_stack((r, phi, z, d))
    else:
        return positions


def get_identifiers(link_data: StrPath) -> list[str]:
    """
    Retrieve the list of identifiers from a data file.

    Parameters
    ----------
    link_data : str or os.PathLike
        Path to the data file created by a sampler instance.

    Returns
    -------
    list
        List of identifiers present in the data file.
    """
    data = load_object(link_data)
    return [
        identifier
        for identifier in data.keys()
        if identifier != "input_params" and identifier != "num_frames"
    ]


def get_data(link_data: StrPath, identifier: str) -> dict:
    """
    Retrieve the data for a specific identifier from a data file.

    Parameters
    ----------
    link_data : str or os.PathLike
        Path to the data file created by a sampler instance.
    identifier : str
        The identifier for which to retrieve the data.

    Returns
    -------
    dict
        The data corresponding to the specified identifier.
    """
    data = load_object(link_data)
    if identifier not in data:
        raise ValueError(f"Identifier '{identifier}' not found in the data file.")
    return data[identifier]


def read_pore_yml(file_path: StrPath) -> dict:
    """
    Read a YAML file containing pore system properties and extract relevant
    depending on the pore shape.

    Parameters
    ----------
    file_path : str or os.PathLike
        Path to the YAML file containing pore system properties.

    Returns
    -------
    dict
        A dictionary containing the extracted pore properties.
    """
    properties = {}
    system_data = load_yaml(file_path)
    if len(system_data) > 2:
        raise NotImplementedError("Only systems with one pore are supported.")
    reservoir = system_data["system"]["reservoir"]
    properties["reservoir"] = reservoir * 10
    if system_data["shape_00"]["shape"] == "CYLINDER":
        if system_data["shape_00"]["parameter"]["central"] != [0, 0, 1]:
            raise NotImplementedError(
                "Only CYLINDER pores with central axis along z (0,0,1) are supported."
            )
        pore_length = 2 * system_data["system"]["centroid"][2] * 10
        box_length = system_data["system"]["dimensions"][2] * 10
        center = np.array(system_data["shape_00"]["parameter"]["centroid"]) * 10
        center[2] = box_length / 2
        gap = (box_length - pore_length - 2 * reservoir) / 2
        pore_range = np.array([reservoir + gap, box_length - reservoir - gap])

        properties["type"] = "cylinder"
        properties["radius"] = system_data["shape_00"]["diameter"] / 2 * 10
        properties["length"] = pore_length
        properties["center"] = center
        properties["range"] = pore_range
    else:
        raise NotImplementedError("Currently, only CYLINDER pores are supported.")

    return properties


def _neighbor_atoms_excluding(
    atom_idx: int,
    exclude_atom: int | None,
    bond_topology: np.ndarray,
    bond_enum: BondsEnumerator,
) -> np.ndarray:
    """
    Find the atoms bonded to `atom_idx`, excluding `atom_idx` itself and one
    occurrence of `exclude_atom` (the edge leading back to the parent atom in
    a nested bonding-environment match).

    Parameters
    ----------
    atom_idx : int
        Index of the atom whose bonded neighbours to look up.
    exclude_atom : int or None
        Index of the parent atom whose bond back to `atom_idx` should not
        count as one of `atom_idx`'s "other" bonds, or None to exclude nothing.
    bond_topology : np.ndarray
        (num_bonds, 2) array of atom index pairs for the current frame.
    bond_enum : ovito.data.BondsEnumerator
        Enumerator used to look up the bonds of a given atom.

    Returns
    -------
    other_atoms : np.ndarray
        Indices of the bonded neighbours of `atom_idx`, excluding itself and
        the single edge back to `exclude_atom`.
    """
    bond_ids = list(bond_enum.bonds_of_particle(atom_idx))
    bonded_atoms = bond_topology[bond_ids].flatten()
    other_atoms = bonded_atoms[bonded_atoms != atom_idx]
    if exclude_atom is not None:
        match = np.where(other_atoms == exclude_atom)[0]
        if match.size:
            other_atoms = np.delete(other_atoms, match[0])
    return other_atoms


_PLACEHOLDER_RE = re.compile(r"^([ \t]*)%\((\w+)\)s[ \t]*$", re.MULTILINE)


class Substitution:
    """Decorator that fills %(name)s placeholders in a docstring.

    Use this to inject a shared block (e.g. a common Parameters section)
    into multiple docstrings without retyping it. Unlike plain %-formatting,
    only whole-line %(name)s placeholders are replaced, so an unrelated bare
    '%' elsewhere in the docstring is left untouched. Each line of the
    replacement text is reindented to match the placeholder's own
    indentation, so it splices cleanly into an indented class docstring.
    """

    def __init__(self, **kwargs: str) -> None:
        self.params = kwargs

    def __call__[T](self, func: T) -> T:
        """Substitute the placeholders in ``func.__doc__`` and return ``func``."""
        if func.__doc__:

            def _replace(match: re.Match[str]) -> str:
                indent, key = match.group(1), match.group(2)
                if key not in self.params:
                    return match.group(0)
                value = str(self.params[key]).strip("\n")
                lines = [indent + line if line else line for line in value.splitlines()]
                return "\n".join(lines)

            func.__doc__ = _PLACEHOLDER_RE.sub(_replace, func.__doc__)
        return func
