import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_sample_object_files

from porereax.sample import Sample
from porereax.utils import load_object

TEST_DATA_DIR = Path(__file__).parent / "data"
atom_lib = {"Si": 1, "O": 2, "H": 3}
masses = {"Si": 28.085, "O": 15.999, "H": 1.008}
traj_file = TEST_DATA_DIR / "test_traj.lammpstrj"
bond_file = TEST_DATA_DIR / "test_bonds.bonds"
start_end_nthframe = (0, 10, 1)

atoms = [
    {"atom": "O", "bonds": ["H", "H"]},
    {"atom": "O", "bonds": ["Si", "H"]},
    {"atom": "O", "bonds": ["H"]},
    {"atom": "Si", "bonds": ["O", "O", "O", "O"]},
    {"atom": "Si", "bonds": ["H", "H", "H", "H"]},
]
bonds = [{"bond": "Si-O", "bonds_A": ["O", "O", "O"], "bonds_B": ["H"]}]
pairs = [({"atom": "O", "bonds": ["Si", "H"]}, {"atom": "O", "bonds": ["H", "H"]})]


def test_sample_initialization():
    Sample(
        atom_lib=atom_lib,
        masses=masses,
        trajectory_file=traj_file,
        bond_file=bond_file,
    )


def test_sample_initialization_with_system_yaml():
    Sample(
        atom_lib=atom_lib,
        masses=masses,
        trajectory_file=traj_file,
        bond_file=bond_file,
        system=TEST_DATA_DIR / "test_pore.yml",
    )


@pytest.mark.parametrize(
    "kwargs, expected_exception, expected_message",
    [
        ({"atom_lib": [1, 2, 3]}, TypeError, "atom_lib must be a dictionary"),
        (
            {"atom_lib": {"Si": 1, "H": 3}, "masses": {"Si": 28.085, "H": 1.008}},
            ValueError,
            "do not match those in atom_lib",
        ),
        (
            {"atom_lib": {"Si": 1, "O": 2, "H": 3, "O2": 2}},
            ValueError,
            "atom_lib must have a one-to-one",
        ),
        (
            {"masses": {"Si": 28.085, "O": 15.999}},
            ValueError,
            "keys must match atom_lib",
        ),
        (
            {"start_end_nthframe": (4, 2, 1)},
            ValueError,
            "Invalid start_end frame range",
        ),
        (
            {"start_end_nthframe": (0, 10, 0)},
            ValueError,
            "Invalid start_end frame range",
        ),
    ],
)
def test_sample_initialization_validation(kwargs, expected_exception, expected_message):
    with pytest.raises(expected_exception, match=expected_message):
        Sample(
            atom_lib=kwargs.get("atom_lib", atom_lib),
            masses=kwargs.get("masses", masses),
            trajectory_file=traj_file,
            bond_file=bond_file,
            start_end_nthframe=kwargs.get("start_end_nthframe", start_end_nthframe),
        )


@pytest.fixture
def full_sampler_with_path(sampler, tmp_path):
    path = tmp_path.as_posix()
    sampler.add_molecule_structure_sampling(path + "/molecule_structures")
    sampler.add_charge_sampling(
        path + "/charge_sampling",
        atoms=atoms,
    )
    sampler.add_bond_length_sampling(
        path + "/bond_order_sampling",
        bonds=bonds,
        dimension="Bond Order",
    )
    sampler.add_bond_length_sampling(
        path + "/bond_length_sampling",
        bonds=bonds,
        dimension="Bond Length",
    )
    sampler.add_angle_sampling(
        path + "/angle_all_sampling", atoms=atoms, num_bins=180, angle="all"
    )
    sampler.add_angle_sampling(
        path + "/angle_H-O-H_sampling", atoms=atoms, num_bins=90, angle="H-O-H"
    )
    sampler.add_density_sampling(
        path + "/density_sampling_time",
        atoms=atoms,
        dimension="Time",
    )
    sampler.add_density_sampling(
        path + "/density_sampling_1d",
        atoms=atoms,
        direction="x",
        dimension="Cartesian1D",
    )
    sampler.add_density_sampling(
        path + "/density_sampling_1d_cond_charge",
        atoms=atoms,
        dimension="Cartesian1D",
        direction="y",
        conditions={"Charge": (0.0, 1.0)},
    )
    sampler.add_density_sampling(
        path + "/density_sampling_1d_cond_angle",
        atoms=atoms,
        dimension="Cartesian1D",
        direction="z",
        conditions={"Angle": (75, 125)},
    )
    sampler.add_density_sampling(
        path + "/density_sampling_2d",
        atoms=atoms,
        dimension="Cartesian2D",
        direction="xy",
    )
    sampler.add_bond_density_sampling(
        path + "/bond_density_sampling_1d",
        bonds=bonds,
        dimension="Cartesian1D",
    )
    sampler.add_bond_density_sampling(
        path + "/bond_density_sampling_2d",
        bonds=bonds,
        dimension="Cartesian2D",
        direction="yz",
    )
    sampler.add_rdf_sampling(
        path + "/rdf_sampling",
        pairs=pairs,
        r_max=5.0,
    )
    sampler.add_reaction_sampling(
        name_out=path + "/test_reaction",
        reactions=[(atoms[0], atoms[1])],
        dimension="Cartesian1D",
    )

    return sampler, path


def test_sample_sampling_parallel(
    full_sampler_with_path, list_of_sample_object_file_names
):
    warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
    full_sampler, path = full_sampler_with_path
    full_sampler.sample(is_parallel=True)

    for file_name in list_of_sample_object_file_names:
        assert_sample_object_files(path + f"/{file_name}", TEST_DATA_DIR / file_name)


def test_sample_sampling_serial(
    full_sampler_with_path, list_of_sample_object_file_names
):
    warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
    full_sampler, path = full_sampler_with_path
    full_sampler.sample(is_parallel=False)

    for file_name in list_of_sample_object_file_names:
        assert_sample_object_files(
            path + f"/{file_name}", TEST_DATA_DIR / file_name, check_for_std=False
        )


@pytest.mark.parametrize("is_parallel", [False, True])
def test_sample_every_nth_frame(tmp_path, is_parallel):
    warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
    sampler = Sample(
        atom_lib=atom_lib,
        masses=masses,
        trajectory_file=traj_file,
        bond_file=bond_file,
        start_end_nthframe=(0, 10, 2),  # frames 0, 2, 4, 6, 8, 10
    )
    name_out = (tmp_path / "density_time").as_posix()
    sampler.add_density_sampling(name_out, atoms=[{"atom": "O"}], dimension="Time")
    sampler.sample(is_parallel=is_parallel, num_cores=3)

    data = load_object(name_out + ".obj")
    assert data["O"]["densities"].shape == (6,)


def test_identify_bonds_same_type_matches_either_atom_order():
    # Four O atoms; "O(H)" atoms are 0 and 3, "O()" atoms are 1 and 2
    sampler = Sample.__new__(Sample)
    sampler.bonds = {
        "(H)O-O()": {"bond": [2, 2], "mol_A": "O(H+O)", "mol_B": "O(O)"},
    }
    molecule_mask = {
        "O(H+O)": np.array([True, False, False, True]),
        "O(O)": np.array([False, True, True, False]),
    }
    bond_topology = np.array([[0, 1], [2, 3], [1, 2], [0, 3]])
    bond_mask = {}
    sampler._identify_bonds(
        bond_mask, bond_topology, np.array([2, 2, 2, 2]), molecule_mask
    )
    # (0, 1) matches in stored order, (2, 3) only reversed, (1, 2) and
    # (0, 3) have both atoms in the same molecule
    assert bond_mask["(H)O-O()"].tolist() == [True, True, False, False]
