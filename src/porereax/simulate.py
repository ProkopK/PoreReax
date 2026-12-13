"""
Simulation setup and management for ReaxFF molecular dynamics simulations.

This module provides functionality to convert GROMACS structure files (.gro) to
LAMMPS data files and generate complete simulation workflows for ReaxFF
simulations. It handles atom type mapping, charge assignment, and creates all
necessary input files for running molecular dynamics simulations on HPC systems.

The module automatically generates:
- LAMMPS data files from GROMACS structures
- LAMMPS input scripts for equilibration and production runs
- Job submission scripts for HPC clusters
- Analysis scripts for post-processing simulation results

Example
-------
>>> from porereax.simulate import Simulate
>>> gro_lib = {"Si": "Si", "O": "O", "OM": "O", "HW": "H", "MW": ""}
>>> gro_charges = {'Si': 2.4, 'O': -1.2, 'H': 0.6, 'OM': -0.8}
>>> atom_masses = {'Si': 28.085, 'O': 15.999, 'H': 1.008}
>>> sim = Simulate(gro_lib, gro_charges, atom_masses, 'system.gro')
>>> sim.set_force_field('reax.ffield')
>>> sim.add_sim('nvt', nsteps=100000, temp=300)
>>> sim.generate()
"""

import os
import shutil
from collections.abc import Callable
from importlib.resources import files
from typing import TextIO

import numpy as np
from jinja2 import Template

from porereax.utils import StrPath, read_pore_yml

# Atom line of a .gro file as parsed by Simulate._line_mapper:
# (res_id, res_name, atom_name, x, y, z, vx, vy, vz)
type GroAtom = tuple[int, str, str, float, float, float, float, float, float]


class Simulate:
    """
    Main class for setting up and managing ReaxFF molecular dynamics simulations.

    This class handles the conversion of GROMACS structure files to LAMMPS format,
    manages atom type mappings and charges, and generates all necessary files for
    running ReaxFF simulations on HPC systems.

    Example
    -------
    >>> gro_lib = {"Si": "Si", "O": "O", "OM": "O", "HW": "H", "MW": ""}
    >>> gro_charges = {'Si': 2.4, 'O': -1.2, 'H': 0.6, 'OM': -0.8}
    >>> atom_masses = {'Si': 28.085, 'O': 15.999, 'H': 1.008}
    >>> sim = Simulate(gro_lib, gro_charges, atom_masses, 'system.gro')
    """

    def __init__(
        self,
        gro_lib: dict[str, str],
        gro_charges: dict[str, float],
        atom_masses: dict[str, float],
        structure_file: StrPath | None = None,
    ) -> None:
        """
        Initialise the Simulate object with atom mappings and structure file.

        Parameters
        ----------
        gro_lib : dict
            Dictionary mapping GROMACS atom names (keys) to ReaxFF atom type
            names (values). Use empty string "" for virtual sites or atoms to
            exclude from ReaxFF simulation.
            Example: {"Si": "Si", "O": "O", "OM": "O", "HW": "H", "MW": ""}
        gro_charges : dict
            Dictionary mapping GROMACS atom names (keys) to partial charges
            (values) in elementary charge units. Must include charges for all
            atoms in gro_lib except those mapped to empty string.
            Example: {'Si': 2.4, 'O': -1.2, 'H': 0.6, 'OM': -0.8}
        atom_masses : dict
            Dictionary mapping ReaxFF atom type names (keys) to atomic masses
            (values) in atomic mass units (amu). Must include masses for all
            atom types used in gro_lib.
            Example: {'Si': 28.085, 'O': 15.999, 'H': 1.008}
        structure_file : str or os.PathLike, optional
            Path to the GROMACS structure file (.gro) to use as input. If
            None, the method will look for 'nvt.gro' in the parent
            directory's 'nvt' folder. Default is None.

        Raises
        ------
        FileNotFoundError
            If the specified structure file does not exist.
        ValueError
            If gro_lib, gro_charges, or atom_masses are not properly
            formatted dictionaries, or if there are missing mappings between
            these dictionaries.

        Notes
        -----
        The constructor performs extensive validation to ensure all required
        mappings are present and correctly formatted. Virtual sites or
        excluded atoms should be mapped to empty string "" in gro_lib.
        """
        self._path = os.getcwd()
        if structure_file is None:
            self._name = os.path.basename(os.path.split(self._path)[0])
            self._structure_file = os.path.join(
                os.path.split(self._path)[0], "nvt", "nvt.gro"
            )
            self._system_file: str | None = os.path.join(
                os.path.split(self._path)[0], "_gro", "pore.yml"
            )
            if not os.path.isfile(self._system_file):
                raise FileNotFoundError(f"System file {self._system_file} not found.")
        else:
            self._name = os.path.basename(self._path)
            self._structure_file = os.path.abspath(structure_file)
            self._system_file = None
        if not os.path.isfile(self._structure_file):
            raise FileNotFoundError(f"Structure file {self._structure_file} not found.")

        # Validate gro_lib
        if not isinstance(gro_lib, dict):
            raise ValueError(
                "gro_lib must be provided as a dictionary mapping atom names "
                "to atom types."
            )
        if not all(isinstance(k, str) for k in gro_lib.keys()):
            raise ValueError(
                "All keys in gro_lib must be strings representing atom names."
            )
        if not all(isinstance(v, str) for v in gro_lib.values()):
            raise ValueError(
                "All values in gro_lib must be strings representing atom "
                "names in the reaxFF force field."
            )
        self._gro_lib = gro_lib
        gro_lib_values = sorted({v for v in gro_lib.values() if v != ""})
        self._type_to_name = dict(enumerate(gro_lib_values, start=1))
        self._name_to_type = {v: k for k, v in self._type_to_name.items()}
        self._num_atom_types = max(self._type_to_name.keys())

        # Validate gro_charges
        if not isinstance(gro_charges, dict):
            raise ValueError(
                "gro_charges must be provided as a dictionary mapping atom "
                "names to charges."
            )
        if not all(isinstance(k, str) for k in gro_charges.keys()):
            raise ValueError(
                "All keys in gro_charges must be strings representing atom names."
            )
        if not all(isinstance(v, (int, float)) for v in gro_charges.values()):
            raise ValueError(
                "All values in gro_charges must be numbers representing charges."
            )
        if not all(
            gro_charges.get(k) is not None for k in gro_lib.keys() if gro_lib[k] != ""
        ):
            raise ValueError(
                'All atom names in gro_lib (except those mapped to "") must '
                "have corresponding charges in gro_charges."
            )
        self._gro_charges = gro_charges

        # Validate atom_masses
        if not isinstance(atom_masses, dict):
            raise ValueError(
                "atom_masses must be provided as a dictionary mapping atom "
                "types to masses."
            )
        if not all(isinstance(k, str) for k in atom_masses.keys()):
            raise ValueError(
                "All keys in atom_masses must be strings representing atom names."
            )
        if not all(isinstance(v, (int, float)) and v > 0 for v in atom_masses.values()):
            raise ValueError(
                "All values in atom_masses must be positive numbers "
                "representing masses."
            )
        if not all(atom_masses.get(v) is not None for v in self._type_to_name.values()):
            raise ValueError(
                "All atoms in gro_lib must have corresponding masses in atom_masses."
            )
        self._atom_masses = atom_masses

        self._job_file: str | None = None
        self._submit_cmd: str | None = None
        self._lammps_command: str | None = None
        self._force_field: str | None = None
        self._sim: list[dict] = []
        self._image_dump: list[dict] | None = None
        self._frozen_atoms: dict[str, int] | None = None
        self._frozen_region = lambda x, y, z: False

    def set_job_file(
        self,
        job_file: StrPath | None = None,
        submit_command: str | None = None,
        lammps_command: str | None = None,
    ) -> None:
        """
        Specify a custom job submission template file and command.

        This method allows you to provide a custom job script template for HPC job
        submission. The template should use Jinja2 syntax and include placeholders
        for job parameters like node count, wall time, and LAMMPS commands.

        Parameters
        ----------
        job_file : str or os.PathLike, optional
            Path to the job submission template file. Must be a valid file that exists.
            The template should be compatible with the HPC scheduler (SLURM, PBS, etc.).
        submit_command : str
            Command to submit jobs to the scheduler (e.g., "sbatch" for SLURM,
            "qsub" for PBS/Torque). Must be a non-empty string. If None, a
            previously set command is kept, otherwise "sbatch" is used.
        lammps_command : str, optional
            Custom command to run LAMMPS. If None
            ``mpirun lmp -in {input_file} -log {log_file}`` is used.
            Use placeholders {input_file} and {log_file} for input and log file
            names. A KOKKOS-enabled LAMMPS build is driven with e.g.
            ``mpirun lmp -in {input_file} -log {log_file} -k on -sf kk
            -pk kokkos neigh half newton on comm host``.

        Raises
        ------
        FileNotFoundError
            If the specified job file does not exist.
        ValueError
            If submit_command is not a non-empty string.

        Notes
        -----
        If this method is not called, a default SLURM template will be used with
        'sbatch' as the submission command.
        If lammps_command is not provided, a default MPI command will be used.

        Example
        -------
        >>> sim.set_job_file(
        ...     '/path/to/custom.job',
        ...     'sbatch',
        ...     'mpirun lmp -in {input_file} -log {log_file}',
        ... )
        """
        # Validate and set job file path
        if job_file is not None:
            if not isinstance(job_file, (str, os.PathLike)) or not os.fspath(job_file):
                raise ValueError("job_file must be a non-empty path.")
            f_path = os.path.abspath(job_file)
        elif self._job_file is not None:
            f_path = self._job_file
        else:
            f_path = os.path.abspath(
                str(files("porereax").joinpath("templates", "reax.job"))
            )

        # Validate and set submit command
        if submit_command is not None:
            if not isinstance(submit_command, str) or submit_command.strip() == "":
                raise ValueError("submit_command must be a non-empty string.")
            s_command = submit_command.strip()
        elif self._submit_cmd is not None:
            s_command = self._submit_cmd
        else:
            s_command = "sbatch"

        # Validate and set LAMMPS command
        if lammps_command is not None:
            if not isinstance(lammps_command, str) or lammps_command.strip() == "":
                raise ValueError("lammps_command must be a non-empty string.")
            l_command = lammps_command.strip()
        elif self._lammps_command is not None:
            l_command = self._lammps_command
        else:
            l_command = "mpirun lmp -in {input_file} -log {log_file}"

        if not os.path.isfile(f_path):
            raise FileNotFoundError(f"Job file {f_path} not found.")
        self._job_file = f_path
        self._submit_cmd = s_command
        self._lammps_command = l_command

    def set_force_field(self, force_field: StrPath) -> None:
        """
        Specify a custom ReaxFF force field parameter file.

        Parameters
        ----------
        force_field : str or os.PathLike
            Path to the ReaxFF force field parameter file (ffield). This file
            contains all the reactive force field parameters for the atom
            types in the system.

        Raises
        ------
        FileNotFoundError
            If the specified force field file does not exist.

        Example
        -------
        >>> sim.set_force_field('/path/to/reax.ffield')
        """
        ffield = os.path.abspath(force_field)

        if not os.path.isfile(ffield):
            raise FileNotFoundError(f"Force field file {ffield} not found.")
        self._force_field = ffield

    def add_image_dump(
        self,
        plane: str = "xy",
        dump_freq: int | None = None,
        zoom: float = 1.5,
        image_width: int = 1200,
        image_height: int = 1200,
        atom_colors: dict[str, str] | None = None,
        atom_sizes: dict[str, float] | None = None,
        map_by_charge: str | None = None,
        kwargs: str | None = None,
    ) -> None:
        """
        Add an image rendering during LAMMPS simulations.
        It allows for the generation of image snapshots of the simulation at
        specified intervals, with customizable viewing planes, zoom levels,
        and atom visualisations.
        Multiple image dumps can be added to the simulation workflow with
        different settings.

        Parameters
        ----------
        plane : str or None, optional
            Viewing plane for the snapshot. Supported values are
            "xy", "xz", "yz". Default is "xy".
        dump_freq : int, optional
            Frequency (in steps) for writing image snapshots.
            If None, uses the same frequency as the trajectory dump.
        zoom : float, optional
            Camera zoom factor for rendered images.
        image_width : int, optional
            Output image width in pixels.
        image_height : int, optional
            Output image height in pixels.
        atom_colors : dict or None, optional
            Optional mapping of atom names to LAMMPS color names
            (example: {"Si": "yellow", "O": "red"}).
        atom_sizes : dict or None, optional
            Optional mapping of atom names to relative sphere sizes for rendering
            (example: {"Si": 1.0, "O": 0.8}).
        map_by_charge : str or None, optional
            If not None, must be a string representing an amap string to
            map atom colors by their partial charges using a color gradient.
            If provided, this overrides atom_colors.
            Example: "-1 2 ca 0.0 3 min royalblue 0 green max orangered"
        kwargs : str or None, optional
            Additional keyword arguments for the LAMMPS dump command.
            This can be used to pass extra options to the dump command.
        """
        if not isinstance(plane, str) or plane not in {"xy", "xz", "yz"}:
            raise ValueError("plane must be one of: 'xy', 'xz', 'yz'.")
        if dump_freq is not None and (
            isinstance(dump_freq, bool)
            or not isinstance(dump_freq, int)
            or dump_freq <= 0
        ):
            raise ValueError("dump_freq must be a positive integer or None.")
        if not isinstance(zoom, (int, float)) or zoom <= 0:
            raise ValueError("zoom must be a positive number.")
        if not isinstance(image_width, int) or image_width <= 0:
            raise ValueError("image_width must be a positive integer.")
        if not isinstance(image_height, int) or image_height <= 0:
            raise ValueError("image_height must be a positive integer.")
        if atom_colors is not None:
            if not isinstance(atom_colors, dict):
                raise ValueError("atom_colors must be provided as a dictionary.")
            if not all(
                isinstance(k, str) and isinstance(v, str)
                for k, v in atom_colors.items()
            ):
                raise ValueError("atom_colors keys and values must be strings.")
            unknown_atoms = [
                atom for atom in atom_colors if atom not in self._name_to_type
            ]
            if unknown_atoms:
                raise ValueError(
                    f"Unknown atom names in atom_colors: {', '.join(unknown_atoms)}."
                )
        if atom_sizes is not None:
            if not isinstance(atom_sizes, dict):
                raise ValueError("atom_sizes must be provided as a dictionary.")
            if not all(
                isinstance(k, str) and isinstance(v, (int, float)) and v > 0
                for k, v in atom_sizes.items()
            ):
                raise ValueError(
                    "atom_sizes keys must be strings and values must be "
                    "positive numbers."
                )
            unknown_atoms = [
                atom for atom in atom_sizes if atom not in self._name_to_type
            ]
            if unknown_atoms:
                raise ValueError(
                    f"Unknown atom names in atom_sizes: {', '.join(unknown_atoms)}."
                )
        if map_by_charge is not None and not isinstance(map_by_charge, str):
            raise ValueError(
                "map_by_charge must be a string representing an amap string or None."
            )
        if kwargs is not None and not isinstance(kwargs, str):
            raise ValueError("kwargs must be a string or None.")

        if self._image_dump is None:
            self._image_dump = []
        self._image_dump.append(
            {
                "plane": plane,
                "dump_freq": dump_freq,
                "zoom": zoom,
                "image_width": image_width,
                "image_height": image_height,
                "atom_colors": atom_colors or {},
                "atom_sizes": atom_sizes or {},
                "map_by_charge": map_by_charge,
                "kwargs": kwargs,
            }
        )

    def _image_dump_template_data(self, step: dict) -> dict:
        """
        Generate template data for image dump settings in LAMMPS input scripts.

        Parameters
        ----------
        step : dict
            Dictionary containing simulation step parameters, including dump frequency.

        Returns
        -------
        dict
            Dictionary containing image dump settings for use in Jinja2 templates.
        """
        if self._image_dump is None:
            return {
                "IMAGE_DUMP_ENABLED": False,
                "IMAGE_DUMPS": [],
            }

        plane_settings = {
            "xy": {
                "theta": 0,
                "phi": 0,
            },
            "xz": {
                "theta": 90,
                "phi": 90,
            },
            "yz": {
                "theta": 90,
                "phi": 0,
            },
        }
        image_dumps = []
        for dump_id, dump in enumerate(self._image_dump):
            plane = dump["plane"]
            view = plane_settings[plane]
            if dump["map_by_charge"]:
                color_modify = (
                    f"dump_modify imagedump_{dump_id} amap {dump['map_by_charge']}"
                )
            else:
                color_modify = f"dump_modify imagedump_{dump_id} "
                for atom_name, color in dump["atom_colors"].items():
                    color_modify += f"acolor {self._name_to_type[atom_name]} {color} "
            size_modify = f"dump_modify imagedump_{dump_id} "
            for atom_name, size in dump["atom_sizes"].items():
                size_modify += f"adiam {self._name_to_type[atom_name]} {size} "

            image_dumps.append(
                {
                    "plane": plane,
                    "dump_id": dump_id,
                    "region_id": f"image_half_{plane}",
                    "dump_freq": dump["dump_freq"] or step["dump_freq"],
                    "zoom": dump["zoom"],
                    "image_width": dump["image_width"],
                    "image_height": dump["image_height"],
                    "view_theta": view["theta"],
                    "view_phi": view["phi"],
                    "center_x": 0.5,
                    "center_y": 0.5,
                    "center_z": 0.5,
                    "color_modify": color_modify
                    if dump["atom_colors"] or dump["map_by_charge"]
                    else "",
                    "size_modify": size_modify if dump["atom_sizes"] else "",
                    "type": "type" if not dump["map_by_charge"] else "q",
                    "kwargs": dump["kwargs"] if dump["kwargs"] else "",
                }
            )

        return {"IMAGE_DUMP_ENABLED": True, "IMAGE_DUMPS": image_dumps}

    def add_sim(
        self,
        type: str,
        nsteps: int,
        temp: float,
        pressure: float = 1.0,
        dt: float = 0.5,
        nodes: int = 1,
        tasks_per_node: int = 64,
        wall_time: str = "20:00:00",
        dump_freq: int = 100,
        thermo_freq: int = 100,
    ) -> None:
        """
        Add a simulation step to the workflow.

        This method adds a molecular dynamics simulation step with specified parameters.
        Multiple simulation steps can be added sequentially to create a multi-stage
        workflow (e.g., equilibration followed by production runs).

        Parameters
        ----------
        type : str
            Ensemble type for the simulation. Common values:
            - 'nvt': Constant number of particles, volume, and temperature
            - 'npt': Constant number of particles, pressure, and temperature
            - 'nve': Constant number of particles, volume, and energy
        nsteps : int
            Number of MD steps to run in this simulation stage.
        temp : float
            Temperature in Kelvin for the simulation.
        pressure : float, optional
            Pressure in atmospheres for NpT simulations. Default is 1 atm.
        dt : float, optional
            Time step in femtoseconds. Default is 0.5 fs.
        nodes : int, optional
            Number of compute nodes to request for this job. Default is 1.
        tasks_per_node : int, optional
            Number of MPI tasks per node. Default is 64.
        wall_time : str, optional
            Maximum wall time for the job in HH:MM:SS format. Default is "20:00:00".
        dump_freq : int, optional
            Frequency (in steps) for writing trajectory snapshots. Default is 100.
        thermo_freq : int, optional
            Frequency (in steps) for writing thermodynamic output. Default is 100.

        Notes
        -----
        Simulation steps are executed in the order they are added. Each step will
        automatically submit the next step upon completion if multiple steps exist.

        Example
        -------
        >>> # Add equilibration run
        >>> sim.add_sim('npt', nsteps=500000, temp=300, pressure=1, dt=0.5)
        >>> # Add production run
        >>> sim.add_sim('nvt', nsteps=50000, temp=300, dt=0.5)
        """
        self._sim.append(
            {
                "type": type,
                "nsteps": nsteps,
                "temp": temp,
                "pressure": pressure,
                "dt": dt,
                "thermo_freq": thermo_freq,
                "dump_freq": dump_freq,
                "nodes": nodes,
                "tasks_per_node": tasks_per_node,
                "wall_time": wall_time,
            }
        )

    def freeze_region(self, region: Callable[[float, float, float], bool]) -> None:
        """
        Freeze atoms in a specified region of the simulation box.

        Parameters
        ----------
        region : callable
            A function that takes three arguments (x, y, z) representing the
            coordinates of an atom in Angstroms and returns True if the atom
            should be frozen, or False otherwise.

        Raises
        ------
        ValueError
            If the provided region is not callable.

        Notes
        -----
        This method modifies the atom types to create frozen versions of the
        specified atom types. Frozen atoms will not move during the
        simulation, allowing for the study of surface interactions or
        confinement effects.
        """
        if not callable(region):
            raise ValueError(
                "region must be a callable function that takes (x, y, z) "
                "and returns a boolean."
            )
        if not self._frozen_atoms:
            self._frozen_atoms = {}
            for a_name, a_type in self._name_to_type.items():
                frozen_name = a_name + "_f"
                frozen_type = a_type + self._num_atom_types
                self._frozen_atoms[frozen_name] = frozen_type
                self._type_to_name[frozen_type] = frozen_name
                self._atom_masses[frozen_name] = self._atom_masses[a_name]
            self._num_atom_types *= 2
            self._name_to_type.update(dict(self._frozen_atoms.items()))
        self._frozen_region = region

    def auto_freeze(
        self, reactive_radius: float = 10.0, reactive_z: float = 10.0
    ) -> None:
        """
        Automatically freeze some atoms of the pore structure and leave a
        reactive layer between frozen and solvent.

        Parameters
        ----------
        reactive_radius : float, optional
            The thickness of the reactive layer in Angstroms. Atoms within
            this distance from the pore wall will remain unfrozen. Default is
            10.0 Angstroms.
        reactive_z : float, optional
            The thickness of the reactive layer in z direction in Angstroms.
            Atoms within this distance from the pore entrance (along z) will
            remain unfrozen. Default is 10.0 Angstroms.

        Raises
        ------
        NotImplementedError
            If the pore type specified in the system YAML file is not
            "cylinder". Currently, only cylindrical pores are supported for
            automatic freezing.
        """
        if self._system_file is None:
            raise ValueError(
                "System file is not specified. Cannot perform auto_freeze "
                "without a system YAML file."
            )
        pore_properties = read_pore_yml(self._system_file)
        if pore_properties["type"] == "cylinder":
            pore_radius = pore_properties["radius"]
            pore_center = pore_properties["center"]
            pore_range = pore_properties["range"]

            def region(x: float, y: float, z: float) -> bool:
                d = np.linalg.norm(np.array([x, y]) - np.array(pore_center[:2]))
                return (
                    d > (pore_radius + reactive_radius)
                    and pore_range[0] + reactive_z + 1
                    < z
                    < pore_range[1] - reactive_z - 1
                )

            self.freeze_region(region)
        else:
            raise NotImplementedError(
                "Only cylindrical pores are supported for auto_freeze."
            )

    def generate(self) -> None:
        """
        Generate all simulation files and scripts.

        This method is the main entry point for generating a complete
        simulation workflow.
        It creates all necessary files for running ReaxFF simulations:

        - Converts GROMACS structure to LAMMPS data file (system.data)
        - Copies ReaxFF force field file (reax.ffield)
        - Generates LAMMPS input scripts for initial equilibration and all
          simulation steps
        - Creates job submission scripts for each simulation stage
        - Generates analysis script (ana.py) for post-processing

        The method automatically chains job submissions so that each simulation step
        submits the next one upon completion.

        Raises
        ------
        ValueError
            If atom names in the structure file are not found in gro_lib or if charges
            are missing from gro_charges.

        Notes
        -----
        - If no job template is specified, uses default SLURM template
        - Virtual sites and excluded atoms (mapped to "" in gro_lib) are filtered out
        - Prints detailed information about system composition and total charge

        Example
        -------
        >>> sim = Simulate(gro_lib, gro_charges, atom_masses, 'system.gro')
        >>> sim.set_force_field('reax.ffield')
        >>> sim.add_sim('nvt', nsteps=100000, temp=300)
        >>> sim.generate()
        Using force field from https://doi.org/10.1063/1.3407433 for Si/O/H systems.
        Box dimensions (Angstroms): [50.0, 50.0, 50.0]
        Total charge in system: 0.0000e
        Atom counts by type:
          Type Si: 100 atoms
          Type O: 200 atoms
        LAMMPS data file written to /path/to/system.data
        """
        # Create and convert gro to lammps data
        self._create_input_file(os.path.join(self._path, "system.data"))

        # Setup and copy force field file
        if self._force_field is None:
            raise ValueError(
                "Force field file is not specified. Please call set_force_field() "
                "before generating simulation files."
            )
        target_force_field = os.path.join(self._path, "reax.ffield")
        if os.path.abspath(self._force_field) != os.path.abspath(target_force_field):
            shutil.copy2(self._force_field, target_force_field)

        if (
            self._job_file is None
            or self._submit_cmd is None
            or self._lammps_command is None
        ):
            self.set_job_file(None, None, None)
        assert self._job_file is not None and self._lammps_command is not None

        # Setup figure folder
        if self._image_dump is not None:
            os.makedirs(os.path.join(self._path, "figures"), exist_ok=True)

        with open(self._job_file) as f:
            job_template = Template(f.read())
        run_template_path = os.path.abspath(
            str(files("porereax").joinpath("templates", "run_n.lmp"))
        )
        with open(run_template_path) as f:
            lmp_step_template = Template(f.read())

        if self._frozen_atoms:
            atoms = " ".join(
                self._type_to_name[1 + (k % (self._num_atom_types // 2))]
                for k in range(self._num_atom_types)
            )
        else:
            atoms = " ".join(
                self._type_to_name[k] for k in range(1, self._num_atom_types + 1)
            )

        for step_idx, step in enumerate(self._sim):
            file_name = f"run_{step_idx}"
            lmp_file = os.path.join(self._path, f"{file_name}.lmp")
            lammps_command = (
                "mkdir -p figures \n" if self._image_dump is not None else ""
            )
            lammps_command += self._lammps_command.format(
                input_file=f"{file_name}.lmp", log_file=f"{file_name}.log"
            )
            with open(lmp_file, "w") as f:
                file_content = lmp_step_template.render(
                    SIMNUMBER=step_idx,
                    TIMESTEP=step["dt"],
                    THERMO_FREQ=step["thermo_freq"],
                    DUMP_FREQ=step["dump_freq"],
                    ATOMS=atoms,
                    SIMULATIONTYPE=step["type"],
                    TEMP=step["temp"],
                    PRESS=step["pressure"],
                    NSTEPS=step["nsteps"],
                    FROZEN_ATOMS=self._frozen_atoms,
                    **self._image_dump_template_data(step),
                )
                f.write(file_content)
            job_file = os.path.join(self._path, f"{file_name}.job")
            with open(job_file, "w") as f:
                file_content = job_template.render(
                    SIMULATIONNODES=step["nodes"],
                    SIMULATIONTASKSPERNODE=step["tasks_per_node"],
                    SIMULATIONTIME=step["wall_time"],
                    SIMULATIONLABEL=f"{self._name}_run_{step_idx}",
                    LAMMPS_COMMAND=lammps_command,
                )
                f.write(file_content)
                if step_idx + 1 < len(self._sim):
                    f.write(f"\n\n{self._submit_cmd} run_{step_idx + 1}.job\n")

        # Create ana files
        ana_template_path = os.path.abspath(
            str(files("porereax").joinpath("templates", "ana.py.j2"))
        )
        with open(ana_template_path) as f:
            ana_template = Template(f.read())
        with open(os.path.join(self._path, "ana.py"), "w") as f:
            file_content = ana_template.render(
                NUMSIMS=len(self._sim),
                NAME_TO_TYPE=self._name_to_type,
                ATOM_MASSES=self._atom_masses,
            )
            f.write(file_content)

    def _line_mapper(self, line: str) -> GroAtom:
        """
        Parse a line from a GROMACS structure file and extract atom information.

        This internal method parses the fixed-width format of GROMACS .gro files and
        converts units from GROMACS conventions (nm, nm/ps) to LAMMPS conventions
        (Angstroms, Angstroms/ps). Also removes numeric suffixes from atom names.

        Parameters
        ----------
        line : str
            A single line from the atom section of a .gro file. Expected format:
            - Columns 1-5: Residue ID
            - Columns 6-10: Residue name
            - Columns 11-15: Atom name
            - Columns 21-28: X coordinate (nm)
            - Columns 29-36: Y coordinate (nm)
            - Columns 37-44: Z coordinate (nm)
            - Columns 45-52: X velocity (nm/ps)
            - Columns 53-60: Y velocity (nm/ps)
            - Columns 61-68: Z velocity (nm/ps)

        Returns
        -------
        tuple
            A tuple containing:
            - res_id (int): Residue ID number
            - res_name (str): Residue name
            - atom_name (str): Atom name with numeric suffixes removed
            - x (float): X coordinate in Angstroms
            - y (float): Y coordinate in Angstroms
            - z (float): Z coordinate in Angstroms
            - vx (float): X velocity in Angstroms/ps
            - vy (float): Y velocity in Angstroms/ps
            - vz (float): Z velocity in Angstroms/ps

        Notes
        -----
        - Coordinates are converted from nm to Angstroms (multiply by 10)
        - Velocities are converted from nm/ps to Angstroms/ps (multiply by 10,
          but then divide by 1000 for ps to fs, net division by 100)
        - Numeric suffixes are stripped from atom names (e.g., 'O1' becomes 'O')
        """
        res_id = int(line[0:5].strip())
        res_name = line[5:10].strip()
        atom_name = line[10:15].strip().translate(str.maketrans("", "", "0123456789"))
        x = float(line[20:28].strip()) * 10
        y = float(line[28:36].strip()) * 10
        z = float(line[36:44].strip()) * 10
        vx = float(line[44:52].strip()) / 100
        vy = float(line[52:60].strip()) / 100
        vz = float(line[60:68].strip()) / 100
        return res_id, res_name, atom_name, x, y, z, vx, vy, vz

    def _read_gro_file(self) -> tuple[list[float], list[GroAtom]]:
        """
        Read and parse a GROMACS structure file.

        This internal method reads the structure file, extracts simulation
        box dimensions, and parses all atom information including positions
        and velocities.

        Returns
        -------
        tuple
            A tuple containing:
            - box_dims (list): List of box dimensions [x, y, z] in Angstroms.
              Converted from nm in the .gro file.
            - gro_data (list): List of tuples, where each tuple contains parsed
              atom information (res_id, res_name, atom_name, x, y, z, vx, vy, vz)
              as returned by _line_mapper method.

        Notes
        -----
        - Box dimensions are read from the last line of the .gro file
        - Atom data is read from lines 3 to second-to-last (skipping header
          and box line)
        - Prints box dimensions to stdout for user verification
        """
        with open(self._structure_file) as file:
            lines = [line for line in file.readlines() if line.strip()]

        box_dims = [float(dim) * 10 for dim in lines[-1].strip().split()]
        print(
            "Box dimensions (Angstroms): "
            f"[{', '.join(f'{dim:.3f}' for dim in box_dims)}]"
        )

        gro_data = [self._line_mapper(line) for line in lines[2:-1]]

        return box_dims, gro_data

    def _write_lammps_header(
        self, file: TextIO, num_atoms: int, box_dims: list[float]
    ) -> None:
        """
        Write the header section of a LAMMPS data file.

        This internal method writes the header information including atom counts,
        atom type counts, simulation box dimensions, and atomic masses. The format
        follows LAMMPS data file conventions.

        Parameters
        ----------
        file : file object
            Open file object in write mode where the header will be written.
        num_atoms : int
            Total number of atoms in the system (excluding virtual sites).
        box_dims : list
            List of box dimensions [x, y, z] in Angstroms. Assumes orthorhombic box
            with lower bounds at 0.0.

        Notes
        -----
        The header includes:
        - Title line
        - Atom and atom type counts
        - Box boundaries (xlo xhi, ylo yhi, zlo zhi)
        - Mass section with masses for each atom type
        """
        file.write("System generated by PoreReax package\n\n")
        file.write(f"{num_atoms} atoms\n")
        file.write(f"{self._num_atom_types} atom types\n\n")
        file.write(f"{0.0:8.3f} {box_dims[0]:8.3f} xlo xhi\n")
        file.write(f"{0.0:8.3f} {box_dims[1]:8.3f} ylo yhi\n")
        file.write(f"{0.0:8.3f} {box_dims[2]:8.3f} zlo zhi\n\n")
        file.write("Masses\n\n")
        for atom_name, mass in self._atom_masses.items():
            file.write(f"{self._name_to_type[atom_name]} {mass:8.3f}\n")

    def _write_lammps_data(self, file: TextIO, gro_data: list[GroAtom]) -> None:
        """
        Write the Atoms and Velocities sections of a LAMMPS data file.

        This internal method writes the atomic coordinates, charges, and velocities
        to the LAMMPS data file. It validates that all atoms have proper type and
        charge assignments and calculates total system charge and atom type counts.

        Parameters
        ----------
        file : file object
            Open file object in write mode where atom data will be written.
        gro_data : list
            List of tuples with atom data as returned by _read_gro_file method.
            Each tuple contains: (res_id, res_name, atom_name, x, y, z, vx, vy, vz).

        Raises
        ------
        ValueError
            If an atom name is not found in gro_lib or if charge information is
            missing from gro_charges for any atom.

        Notes
        -----
        - Uses 'charge' atom style format: atom-ID molecule-ID atom-type q x y z
        - Prints total system charge and atom counts by type to stdout
        - Charge neutrality should be verified by the user from printed output
        """
        charge_count = 0.0
        atom_count = dict.fromkeys(range(1, self._num_atom_types + 1), 0)
        file.write("\nAtoms\n\n")
        for i, data in enumerate(gro_data, start=1):
            res_id, _, atom_name, x, y, z, _, _, _ = data
            atom_type = self._name_to_type.get(self._gro_lib.get(atom_name, ""))
            charge = self._gro_charges.get(atom_name)
            if atom_type is None:
                raise ValueError(f"Atom name '{atom_name}' not found in gro_lib.")
            if charge is None:
                raise ValueError(
                    f"Charge for atom name '{atom_name}' not found in gro_charges."
                )
            if self._frozen_atoms and self._frozen_region(x, y, z):
                atom_type += self._num_atom_types // 2
            charge_count += float(f"{charge:.4f}")
            atom_count[atom_type] += 1
            file.write(
                f"{i:5d} {res_id:5d} {atom_type:5d} {charge:8.4f} {x:8.3f} "
                f"{y:8.3f} {z:8.3f}\n"
            )
        file.write("\nVelocities\n\n")
        for i, data in enumerate(gro_data, start=1):
            _, _, _, _, _, _, vx, vy, vz = data
            file.write(f"{i:5d} {vx: 2.6f} {vy: 2.6f} {vz: 2.6f}\n")

        print(f"Total charge in system: {charge_count:.4f}e")
        print("Atom counts by type:")
        for atom_type, count in atom_count.items():
            print(f"  Type {self._type_to_name[atom_type]}: {count} atoms")

    def _create_input_file(self, out_path: StrPath) -> None:
        """
        Create a complete LAMMPS data file from GROMACS structure file.

        This internal method orchestrates the reading of the GROMACS structure file,
        filtering of virtual sites, and writing of the complete LAMMPS data file
        including header, masses, atom coordinates, and velocities.

        Parameters
        ----------
        out_path : str or os.PathLike
            Path where the output LAMMPS data file should be written.

        Notes
        -----
        - Automatically filters out atoms mapped to empty string "" in gro_lib
          (e.g., virtual sites from TIP4P water model)
        - Prints box dimensions, total charge, and atom counts to stdout
        - The created file is in LAMMPS 'charge' atom style format
        """
        box_dims, gro_data = self._read_gro_file()
        gro_data = [
            data for data in gro_data if self._gro_lib.get(data[2], 0) != ""
        ]  # Filter out ghost particles e.g. from tip4p water model
        num_atoms = len(gro_data)
        with open(out_path, "w") as file:
            self._write_lammps_header(file, num_atoms, box_dims)
            self._write_lammps_data(file, gro_data)
        print(f"LAMMPS data file written to {out_path}")
