"""
Module providing parent Sampler classes

The module provides :class:`Sampler`, :class:`AtomSampler`, and
:class:`BondSampler` as base classes for sampling various properties of MD
simulations.
"""

import abc
import itertools
import os
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from ovito.data import BondsEnumerator, DataCollection

import porereax.regions as regions
import porereax.utils as utils
from porereax.regions import Region
from porereax.utils import Substitution

_SAMPLER_INIT_PARAMS = """
dimension : str
    Dimension along which to sample.
region : str or Callable
    Region specification for sampling.
    Can be a string defining a geometric region or a function that takes
    coordinates and returns a boolean mask.
context : SamplerContext
    Settings shared by all samplers of a run.
"""

_NAME_OUT_PARAM = """
name_out : str
    Name of the output file of the sampler data
"""

_ATOM_SAMPLER_INIT_PARAMS = (
    _NAME_OUT_PARAM
    + """
atoms : list
    List of atoms to sample, each specified as a dictionary with keys:

    - "atom": str, the atom type
    - "bonds": list, optional, list of bonded atom types. Each entry may
      either be a plain atom type string (no constraint on what that
      neighbour is itself bonded to) or a dictionary with the same "atom"/
      "bonds" shape, describing a required bonding environment for that
      specific neighbour one hop further out. Nesting may repeat to
      describe arbitrarily deep bonding environments. An entry's atom type
      (plain string or the "atom" key of a nested dictionary) may be "X" to
      match any atom type; a nested "X" entry may still carry its own
      "bonds" requirement, constraining that wildcard neighbour's further
      bonding environment without constraining its own type.
"""
    + _SAMPLER_INIT_PARAMS
)

_BOND_SAMPLER_INIT_PARAMS = (
    _NAME_OUT_PARAM
    + """
bonds : list
    List of bonds to sample, each specified as a dictionary with keys:

    - "bond": str, the bond in format "A-B"
    - "bonds_A": list, optional, list of bonded atom types for atom A. Each
      entry may be a plain atom type string or a nested dictionary
      describing a required bonding environment for that neighbour, see
      "bonds" in :class:`AtomSampler`, including "X" as a wildcard atom
      type.
    - "bonds_B": list, optional, list of bonded atom types for atom B, with
      the same nested-dictionary support as "bonds_A".
"""
    + _SAMPLER_INIT_PARAMS
)


def _permutate_bonds(
    bonds: list[str], atom_lib: dict[str, int], class_name: str
) -> list[list[int]]:
    """
    Generate all permutations of bonded atom types, considering 'X' as wildcard.

    Parameters
    ----------
    bonds : list
        List of bonded atom type strings.
    atom_lib : dict
        Dictionary mapping atom type strings to their type IDs.
    class_name : str
        Name of the calling class for error messages.

    Returns
    -------
    bond_permutations : list
        List of lists containing all permutations of bonded atom type IDs.
    """
    options: list[Iterable[int]] = []
    for bonded_atom in bonds:
        if bonded_atom in atom_lib:
            options.append([atom_lib[bonded_atom]])
        elif bonded_atom == "X":
            options.append(atom_lib.values())
        else:
            raise ValueError(
                f"Error in {class_name}: Bonded atom {bonded_atom} not found "
                "in atom library."
            )
    expanded = itertools.product(*options)
    bond_permutations = []
    seen_permutations = set()
    for e in expanded:
        for perm in set(itertools.permutations(e)):
            if perm not in seen_permutations:
                seen_permutations.add(perm)
                bond_permutations.append(list(perm))
    return bond_permutations


def _normalize_bond_entry(entry: str | dict, class_name: str) -> dict:
    """
    Normalise one entry of a "bonds"/"bonds_A"/"bonds_B" list to a
    ``{"atom": str, "bonds": list or None}`` dictionary, validating its shape.

    A plain string entry (today's flat format) becomes an unconstrained
    entry; a dictionary entry may additionally carry its own nested "bonds"
    key, describing a required bonding environment for that specific
    neighbour one hop further out.

    Parameters
    ----------
    entry : str or dict
        One entry of a bonds list.
    class_name : str
        Name of the calling class for error messages.

    Returns
    -------
    normalized : dict
        Dictionary with keys "atom" (str) and "bonds" (list or None).
    """
    if isinstance(entry, str):
        return {"atom": entry, "bonds": None}
    if isinstance(entry, dict):
        if "atom" not in entry or not isinstance(entry["atom"], str):
            raise ValueError(
                f"Error in {class_name}: each nested bond entry requires an "
                "'atom' key with a string value."
            )
        bonds = entry.get("bonds", None)
        if bonds is not None and not isinstance(bonds, list):
            raise ValueError(
                f"Error in {class_name}: the nested 'bonds' key must be a "
                "list if provided."
            )
        return {"atom": entry["atom"], "bonds": bonds}
    raise ValueError(
        f"Error in {class_name}: each bond entry must be either a string or "
        "a dictionary with an 'atom' key."
    )


def _validate_bonds_list(bonds: list | None, class_name: str) -> None:
    """
    Recursively validate a "bonds"/"bonds_A"/"bonds_B" list.

    Parameters
    ----------
    bonds : list or None
        List of bond entries (strings or nested dictionaries), or None.
    class_name : str
        Name of the calling class for error messages.

    Raises
    ------
    ValueError
        If the list, or any nested entry within it, has an invalid shape.
    """
    if bonds is None:
        return
    if not isinstance(bonds, list):
        raise ValueError(
            f"Error in {class_name}: 'bonds' key must be a list if provided."
        )
    for entry in bonds:
        normalized = _normalize_bond_entry(entry, class_name)
        _validate_bonds_list(normalized["bonds"], class_name)


def _build_mol_dictionary(
    atom: str,
    bonds: list | None,
    atom_lib: dict[str, int],
    class_name: str,
    initial: bool,
) -> tuple[str, dict]:
    """
    Build molecule dictionary for sampling.

    Parameters
    ----------
    atom : str
        Atom type string.
    bonds : list or None
        List of bonded atom type entries (strings or nested dictionaries
        describing a required bonding environment one hop further out), or
        None.
    atom_lib : dict
        Dictionary mapping atom type strings to their type IDs.
    class_name : str
        Name of the calling class for error messages.
    initial : bool
        Whether this is the initial call (root atom) or a recursive call for
        a bonded neighbour.

    Returns
    -------
    identifier : str
        Unique identifier for the molecule.
    mol : dict
        Molecule dictionary with keys:

        - "atom": the atom type ID (or "X" for a wildcard atom).
        - "bonds": bonded atom type ID permutations (see
          :func:`_permutate_bonds`), or None if unconstrained.
        - "bonds_spec": None unless at least one bonded neighbour carries its
          own nested bonding requirement, in which case a list (one entry
          per required neighbour, in the same order as "bonds") of
          ``{"type_ids": frozenset, "mol": mol}`` dictionaries, where "mol"
          is that neighbour's own recursively built molecule dictionary.
    """
    if atom in atom_lib:
        atom_id: int | str = atom_lib[atom]
    elif atom == "X":
        if initial:
            raise ValueError(
                f"Error in {class_name}: Root atom cannot be a wildcard 'X'."
            )
        atom_id = "X"
    else:
        raise ValueError(
            f"Error in {class_name}: Atom {atom} not found in atom library."
        )

    if bonds is None:
        return atom, {"atom": atom_id, "bonds": None, "bonds_spec": None}

    normalized = [_normalize_bond_entry(entry, class_name) for entry in bonds]
    sub_results = [
        _build_mol_dictionary(
            entry["atom"], entry["bonds"], atom_lib, class_name, False
        )
        for entry in normalized
    ]
    order = sorted(range(len(sub_results)), key=lambda i: sub_results[i][0])
    sorted_identifiers = [sub_results[i][0] for i in order]
    sorted_mols = [sub_results[i][1] for i in order]
    top_level_names = [normalized[i]["atom"] for i in order]

    identifier = atom + "(" + "+".join(sorted_identifiers) + ")"
    bond_permutations = _permutate_bonds(top_level_names, atom_lib, class_name)

    if any(sub_mol["bonds"] is not None for sub_mol in sorted_mols):
        bonds_spec = [
            {
                "type_ids": frozenset(atom_lib.values())
                if name == "X"
                else frozenset({atom_lib[name]}),
                "mol": sub_mol,
            }
            for name, sub_mol in zip(top_level_names, sorted_mols, strict=True)
        ]
    else:
        bonds_spec = None

    mol = {"atom": atom_id, "bonds": bond_permutations, "bonds_spec": bonds_spec}
    return identifier, mol


def _sorted_bond_identifiers(
    bonds: list, atom_lib: dict[str, int], class_name: str
) -> list[str]:
    """
    Compute the sorted list of molecule identifiers for a "bonds_A"/"bonds_B"
    list, without appending the bond partner atom.

    Used by :class:`BondSampler` to build its bond-level identifier (which
    only reflects the additional neighbours the user specified, not the bond
    partner that gets appended internally before building each endpoint's
    full molecule dictionary).

    Parameters
    ----------
    bonds : list
        List of bond entries (strings or nested dictionaries).
    atom_lib : dict
        Dictionary mapping atom type strings to their type IDs.
    class_name : str
        Name of the calling class for error messages.

    Returns
    -------
    identifiers : list
        Sorted list of molecule identifier strings, one per entry in `bonds`.
    """
    normalized = [_normalize_bond_entry(entry, class_name) for entry in bonds]
    identifiers = [
        _build_mol_dictionary(
            entry["atom"], entry["bonds"], atom_lib, class_name, False
        )[0]
        for entry in normalized
    ]
    return sorted(identifiers)


def _validate_double_atoms(
    doubles: list,
    class_name: str,
    attribute_name: str,
    allow_none: bool = False,
) -> None:
    """
    Validate the format of double atom pairs for sampling.

    Parameters
    ----------
    doubles : list
        List of atom pairs to validate.
    class_name : str
        Name of the calling class (for error messages).
    attribute_name : str
        Name of the attribute being validated (for error messages).
    allow_none : bool, optional
        Whether to allow None values in the pairs. Default is False.

    Raises
    ------
    ValueError
        If the pairs are not in the expected format or contain invalid atom
        types.
    """
    if not isinstance(doubles, list) or len(doubles) == 0:
        raise ValueError(
            f"{class_name} '{attribute_name}' parameter must be a non-empty list."
        )
    for double in doubles:
        if not isinstance(double, (list, tuple)) or len(double) != 2:
            raise ValueError(
                f"{class_name} '{attribute_name}' parameter must be a list "
                "of doubles (lists or tuples of length 2)."
            )
        atom1, atom2 = double
        if (
            not isinstance(atom1, dict) or not isinstance(atom2, dict)
        ) and not allow_none:
            raise ValueError(
                f"{class_name} '{attribute_name}' parameter must contain "
                "dictionaries with 'atom' and optional 'bonds' keys."
            )
        elif allow_none and (
            not (atom1 is None and isinstance(atom2, dict))
            and not (atom2 is None and isinstance(atom1, dict))
            and not (isinstance(atom1, dict) and isinstance(atom2, dict))
        ):
            raise ValueError(
                f"{class_name} '{attribute_name}' parameter must contain "
                "dictionaries with 'atom' and optional 'bonds' keys, while "
                "one of the double can be None."
            )
        if (atom1 is not None and "atom" not in atom1) or (
            atom2 is not None and "atom" not in atom2
        ):
            raise ValueError(
                f"{class_name} '{attribute_name}' parameter dictionaries "
                "must have an 'atom' key."
            )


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


def _combine_histogram(data: dict, count_key: str, sum_key: str) -> dict:
    """
    Combine one identifier's histogram data collected from multiple processes.

    Parameters
    ----------
    data : dict
        Dictionary containing data for a single identifier from each process:
        "hist", "bin_edges", "num_frames", "std" (sum of the squared values),
        `count_key` and `sum_key`.
    count_key : str
        Key of the number of sampled values, also used in the result.
    sum_key : str
        Key of the sum of the sampled values.

    Returns
    -------
    dict
        Combined data for this identifier. The mean is NaN without values.
    """
    num_frames = np.sum(data["num_frames"])
    count = np.sum(data[count_key])
    bin_edges = data["bin_edges"][0]

    # Compute mean and standard error of the mean (SEM)
    mean = np.sum(data[sum_key]) / count if count > 0 else np.nan
    worker_counts = np.array(data[count_key])
    worker_sums = np.array(data[sum_key])
    valid_workers = worker_counts > 0
    worker_means = worker_sums[valid_workers] / worker_counts[valid_workers]
    mean_std = (
        np.std(worker_means, ddof=1) / np.sqrt(len(worker_means))
        if len(worker_means) > 1
        else np.nan
    )

    # Mean counts per sampled frame
    hist = (
        np.sum(data["hist"], axis=0) / num_frames
        if num_frames > 0
        else np.zeros(len(bin_edges) - 1)
    )

    # Compute standard deviation of distribution, clamp due to numerical errors
    std = (
        np.sqrt(max(np.sum(data["std"]) / count - mean**2, 0.0))
        if count > 0
        else np.nan
    )

    return {
        "num_frames": num_frames,
        count_key: count,
        "mean": mean,
        "hist": hist,
        "std": std,
        "mean_std": mean_std,
        "hist_std": _hist_std(data),
        "bin_edges": bin_edges,
    }


@dataclass(frozen=True)
class SamplerContext:
    """
    Settings shared by all samplers of a run.

    Parameters
    ----------
    process_id : int
        Process ID for parallel processing, -1 for the main process.
    atom_lib : dict
        Dictionary mapping atom type strings to their type IDs.
    masses : dict
        Dictionary mapping atom type strings to their masses.
    num_frames : int
        Number of frames sampled by this process.
    num_previous_frames : int
        Number of selected frames before this process's own frames, 0 for the
        first or only process. This can be used to look back at previous
        frames for sampling, e.g. to compare each frame with the previous one.
    box : np.ndarray
        Simulation box dimensions.
    system_properties : dict or None
        Pore properties, see :func:`porereax.utils.read_pore_yml`.
    """

    process_id: int
    atom_lib: dict[str, int]
    masses: dict[str, float]
    num_frames: int
    num_previous_frames: int
    box: np.ndarray
    system_properties: dict | None


@dataclass(frozen=True)
class FrameData:
    """
    Everything the samplers can read about one frame.

    Derived quantities are computed on first use and shared by all samplers.

    Parameters
    ----------
    frame_id : int
        Frame index in perspective of the subprocess (starts from 0 for each
        subprocess). Negative for the frames before them, which are passed to
        :meth:`Sampler.warm_up`.
    frame : ovito.data.DataCollection
        Current frame from OVITO containing atomic data.
    bond_enum : ovito.data.BondsEnumerator
        Enumerator used to look up the bonds of a given atom.
    molecule_mask : dict
        Dictionary mapping molecule identifiers to boolean masks indicating
        which atoms belong to that molecule. Reused for the next frame, so
        copy it to keep it.
    molecule_bond_atoms : dict
        Dictionary mapping molecule identifiers to their bonded atom indices.
        Reused for the next frame, so copy it to keep it.
    bond_mask : dict
        Dictionary mapping bond identifiers to boolean masks indicating which
        bonds belong to that identifier.
    system_properties : dict or None
        Pore properties, see :func:`porereax.utils.read_pore_yml`.
    """

    frame_id: int
    frame: DataCollection
    bond_enum: BondsEnumerator
    molecule_mask: dict[str, np.ndarray]
    molecule_bond_atoms: dict[str, np.ndarray]
    bond_mask: dict[str, np.ndarray]
    system_properties: dict | None

    @cached_property
    def atom_types(self) -> np.ndarray:
        """Type ID of each atom, shape (N,)."""
        return np.asarray(self.frame.particles.particle_types)

    @cached_property
    def positions(self) -> np.ndarray:
        """Cartesian atom positions, shape (N, 3)."""
        return np.asarray(self.frame.particles.positions)

    @cached_property
    def positions_transformed(self) -> np.ndarray:
        """Atom positions as returned by :func:`porereax.utils.transform_positions`."""
        return utils.transform_positions(self.positions, self.system_properties)

    @cached_property
    def charges(self) -> np.ndarray:
        """Atom charges, shape (N,). Zero if the trajectory has no charges."""
        particles = self.frame.particles
        if "Charge" in particles:
            return np.asarray(particles["Charge"])
        return np.zeros(particles.count)

    @cached_property
    def bond_topology(self) -> np.ndarray:
        """Atom index pair of each bond, shape (num_bonds, 2)."""
        return np.asarray(self.frame.particles.bonds.topology)


@Substitution(params=_SAMPLER_INIT_PARAMS, name_out=_NAME_OUT_PARAM)
class Sampler(abc.ABC):
    """
    Base sampler class.

    Parameters
    ----------
    %(name_out)s
    %(params)s
    """

    lookback: int = 0

    def __init__(
        self,
        name_out: str,
        dimension: str,
        region: Region,
        context: SamplerContext,
    ) -> None:
        if not isinstance(name_out, str) or name_out == "":
            raise ValueError(
                f"{self.__class__.__name__} requires a valid 'name_out' "
                "string parameter."
            )
        if isinstance(region, str):
            region_function = regions.get_region_function(
                region, context.box, context.system_properties
            )
            region_name = region
        elif callable(region):
            region_function = region
            region_name = "Custom Function"
        else:
            raise ValueError(
                f"{self.__class__.__name__} requires a valid 'region' "
                "parameter as a string or callable function."
            )

        self._validate_region_function(region_function)
        self._region = region_function
        self._name_out = name_out
        self._file_out = name_out + f"_proc_{context.process_id}.pkl"
        self._dimension = dimension
        self._process_id = context.process_id
        self._atom_lib = context.atom_lib
        self._masses = context.masses
        self._num_frames = context.num_frames
        self._box = context.box
        self._system_properties = context.system_properties
        self._molecules: dict[str, dict] = {}
        self._data: dict = {}
        self._input: dict = {}
        self._input.update(
            {
                "name_out": name_out,
                "dimension": dimension,
                "region": region_name,
                "box": context.box,
                "system_properties": context.system_properties,
                "sampler_type": self.__class__.__name__,
            }
        )

    def save_object(self) -> None:
        """
        Save the sampler data to a file.
        """
        self._data.update({"input_params": self._input})
        utils.save_object(self._data, self._file_out)

    @abc.abstractmethod
    def sample(self, data: FrameData) -> None:
        """
        Sample data for the current frame.

        Parameters
        ----------
        data : FrameData
            Atoms, bonds and identified molecules of the current frame.
        """

    def warm_up(self, data: FrameData) -> None:
        """
        Read a frame before this process's own frames without recording it.

        Called for the last min(lookback, num_previous_frames) of the selected
        frames before the first call of :meth:`sample`. Does nothing by
        default.

        Parameters
        ----------
        data : FrameData
            Atoms, bonds and identified molecules of the earlier frame, with
            a negative ``frame_id``.
        """
        return

    def join_samplers(self, num_cores: int) -> None:
        """
        Collect and combine sampler data from multiple processes. This saves the
        combined data to a single '<name_out>.obj' file and removes the
        individual process files. This process is only executed by the
        main process (process_id == -1).

        Parameters
        ----------
        num_cores : int
            Number of parallel processes used for sampling.
        """
        data_list = self._collect_sampler_data(num_cores)

        combined_data = {"input_params": data_list.pop("input_params", None)}
        for identifier, data in data_list.items():
            combined_data[identifier] = self._combine_identifier(identifier, data)
        utils.save_object(combined_data, self._name_out + ".obj")

    def _iter_process_data(self, num_cores: int) -> Iterator[dict]:
        """
        Load and yield each process's raw sampler data, removing its file afterwards.

        Only the main process (process_id == -1) yields anything; any other
        process yields nothing.

        Parameters
        ----------
        num_cores : int
            Number of parallel processes used for sampling.

        Yields
        ------
        proc_data : dict
            Raw data saved by :meth:`save_object` for one process.
        """
        if self._process_id != -1:
            return
        for process_id in range(num_cores) if num_cores > 1 else [-1]:
            file_path = self._name_out + f"_proc_{process_id}.pkl"
            proc_data = utils.load_object(file_path)
            os.remove(file_path)
            yield proc_data

    def _collect_sampler_data(self, num_cores: int) -> dict:
        """
        Collect sampler data from multiple processes.

        Parameters
        ----------
        num_cores : int
            Number of parallel processes used for sampling.

        Returns
        -------
        data_list : dict
            Dictionary containing collected data from all processes.
        """
        data_list = {}
        for proc_data in self._iter_process_data(num_cores):
            input_params = proc_data.pop("input_params", None)
            data_list["input_params"] = input_params
            for identifier, data in proc_data.items():
                if identifier not in data_list:
                    data_list[identifier] = {}
                for key, value in data.items():
                    if key not in data_list[identifier]:
                        data_list[identifier][key] = []
                    data_list[identifier][key].append(value)
        return data_list

    @abc.abstractmethod
    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        """
        Combine data for a specific identifier across multiple processes.

        Parameters
        ----------
        identifier : str
            The identifier for which to combine data.
        data : dict
            Dictionary containing lists of data from each process for the
            given identifier.

        Returns
        -------
        combined_data : dict
            Dictionary containing the combined data for the given identifier.
        """

    def get_mols(self) -> dict[str, dict]:
        """
        Retrieve the defined molecules for sampling.

        Returns
        -------
        molecules : dict
            Dictionary of molecules defined for sampling.
        """
        return self._molecules

    def _validate_region_function(
        self, region_function: Callable[[np.ndarray], np.ndarray]
    ) -> None:
        """
        Validate the region function to ensure it returns a boolean mask for
        given coordinates.

        Parameters
        ----------
        region_function : callable
            Function that takes coordinates and returns a boolean mask.

        Raises
        ------
        ValueError
            If the region function does not return a valid boolean mask.
        """
        test_coords = np.array([[0.0, 0.0, 0.0]])
        try:
            mask = region_function(test_coords)
            if (
                not isinstance(mask, np.ndarray)
                or mask.dtype != bool
                or mask.shape != (1,)
            ):
                raise ValueError(
                    f"Region function for {self.__class__.__name__} must "
                    "return a boolean numpy array of shape (N,) for input "
                    "coordinates of shape (N, 3)."
                )
        except Exception as e:
            raise ValueError(
                f"Error in region function for {self.__class__.__name__}: {e}"
            ) from e


@Substitution(params=_ATOM_SAMPLER_INIT_PARAMS)
class AtomSampler(Sampler):
    """
    Sampler class for atom-based properties.

    Parameters
    ----------
    %(params)s
    """

    def __init__(
        self,
        name_out: str,
        atoms: list[dict],
        dimension: str,
        region: Region,
        context: SamplerContext,
    ) -> None:
        super().__init__(name_out, dimension, region, context)
        if not isinstance(atoms, list) or len(atoms) == 0:
            raise ValueError(
                f"{self.__class__.__name__} requires a non-empty list of atoms."
            )
        for atom_info in atoms:
            if "atom" not in atom_info or not isinstance(atom_info["atom"], str):
                raise ValueError(
                    f"{self.__class__.__name__} requires each atom entry to "
                    "have an 'atom' key with a string value."
                )
            _validate_bonds_list(atom_info.get("bonds"), self.__class__.__name__)
            atom = atom_info["atom"]
            bonds = atom_info.get("bonds", None)
            identifier, mol = _build_mol_dictionary(
                atom, bonds, context.atom_lib, self.__class__.__name__, True
            )
            self._molecules[identifier] = mol


@Substitution(params=_BOND_SAMPLER_INIT_PARAMS)
class BondSampler(Sampler):
    """
    Sampler class for bond-based properties.

    Parameters
    ----------
    %(params)s
    """

    def __init__(
        self,
        name_out: str,
        bonds: list[dict],
        dimension: str,
        region: Region,
        context: SamplerContext,
    ) -> None:
        super().__init__(name_out, dimension, region, context)
        if not isinstance(bonds, list) or len(bonds) == 0:
            raise ValueError(
                f"{self.__class__.__name__} requires a non-empty list of bonds."
            )
        self._bonds: dict[str, dict] = {}
        for bond_info in bonds:
            if "bond" not in bond_info or not isinstance(bond_info["bond"], str):
                raise ValueError(
                    f"{self.__class__.__name__} requires each bond entry to "
                    "have a 'bond' key with a string value."
                )
            if len(bond_info["bond"].split("-")) != 2:
                raise ValueError(
                    f"{self.__class__.__name__} requires the 'bond' key to "
                    "be in the format 'A-B'."
                )
            _validate_bonds_list(bond_info.get("bonds_A"), self.__class__.__name__)
            _validate_bonds_list(bond_info.get("bonds_B"), self.__class__.__name__)

            bond = bond_info["bond"]
            atom_A, atom_B = bond.split("-")
            bonds_A = bond_info.get("bonds_A", None)
            bonds_B = bond_info.get("bonds_B", None)
            bonds_A = bonds_A.copy() if bonds_A is not None else None
            bonds_B = bonds_B.copy() if bonds_B is not None else None
            bond_info_A = (
                "("
                + "_".join(
                    _sorted_bond_identifiers(
                        bonds_A, context.atom_lib, self.__class__.__name__
                    )
                )
                + ")"
                if bonds_A is not None
                else ""
            )
            bond_info_B = (
                "("
                + "_".join(
                    _sorted_bond_identifiers(
                        bonds_B, context.atom_lib, self.__class__.__name__
                    )
                )
                + ")"
                if bonds_B is not None
                else ""
            )
            identifier = bond_info_A + atom_A + "-" + atom_B + bond_info_B

            if bonds_A is not None:
                bonds_A.append(atom_B)
            if bonds_B is not None:
                bonds_B.append(atom_A)

            mol_identifier_A, mol_A = _build_mol_dictionary(
                atom_A, bonds_A, context.atom_lib, self.__class__.__name__, True
            )
            mol_identifier_B, mol_B = _build_mol_dictionary(
                atom_B, bonds_B, context.atom_lib, self.__class__.__name__, True
            )
            self._molecules[mol_identifier_A] = mol_A
            self._molecules[mol_identifier_B] = mol_B

            self._bonds[identifier] = {
                "bond": [context.atom_lib[atom_A], context.atom_lib[atom_B]],
                "mol_A": mol_identifier_A,
                "mol_B": mol_identifier_B,
            }

    def get_bonds(self) -> dict[str, dict]:
        """
        Retrieve the defined bonds for sampling.

        Returns
        -------
        bonds : dict
            Dictionary of bonds defined for sampling.
        """
        return self._bonds
