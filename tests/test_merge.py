import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import assert_sample_object_files
from numpy.testing import assert_allclose, assert_array_equal

from porereax import merge_data, plot_data
from porereax.sample import Sample
from porereax.utils import load_object, save_object

TEST_DATA_DIR = Path(__file__).parent / "data"
atom_lib = {"Si": 1, "O": 2, "H": 3}
masses = {"Si": 28.085, "O": 15.999, "H": 1.008}

atoms = [
    {"atom": "O", "bonds": ["H", "H"]},
    {"atom": "O", "bonds": ["Si", "H"]},
    {"atom": "Si", "bonds": ["O", "O", "O", "O"]},
]
bonds = [{"bond": "Si-O", "bonds_A": ["O", "O", "O"], "bonds_B": ["H"]}]
pairs = [({"atom": "O"}, {"atom": "H"})]
reactions = [({"atom": "O", "bonds": ["H", "H"]}, {"atom": "O", "bonds": ["H"]})]

FILE_NAMES = [
    "molecule_structures",
    "charge",
    "bond_length",
    "angle",
    "density_time",
    "density_1d",
    "density_2d",
    "bond_density_time",
    "bond_density_1d",
    "rdf",
    "reaction_1d",
    "reaction_time",
]


def _sample_run(path: Path, start_end_nthframe: tuple):
    """Sample the test trajectory with every sampler type into `path`."""
    warnings.filterwarnings("ignore", message=".*OVITO.*PyPI")
    path.mkdir()
    out = path.as_posix() + "/"
    sampler = Sample(
        atom_lib,
        masses,
        TEST_DATA_DIR / "test_traj.lammpstrj",
        TEST_DATA_DIR / "test_bonds.bonds",
        start_end_nthframe=start_end_nthframe,
    )
    sampler.add_molecule_structure_sampling(out + "molecule_structures")
    sampler.add_charge_sampling(out + "charge", atoms=atoms)
    sampler.add_bond_length_sampling(out + "bond_length", bonds=bonds)
    sampler.add_angle_sampling(out + "angle", atoms=atoms)
    sampler.add_density_sampling(out + "density_time", atoms, "Time")
    sampler.add_density_sampling(out + "density_1d", atoms, "Cartesian1D")
    sampler.add_density_sampling(
        out + "density_2d", atoms, "Cartesian2D", num_bins=20, direction="xy"
    )
    sampler.add_bond_density_sampling(out + "bond_density_time", bonds, "Time")
    sampler.add_bond_density_sampling(out + "bond_density_1d", bonds, "Cartesian1D")
    sampler.add_rdf_sampling(out + "rdf", pairs=pairs, r_max=5.0)
    sampler.add_reaction_sampling(out + "reaction_1d", reactions, "Cartesian1D")
    sampler.add_reaction_sampling(out + "reaction_time", reactions, "Time")
    sampler.sample(is_parallel=False)
    return out


@pytest.fixture(scope="module")
def sampled_runs(tmp_path_factory):
    """Frames 0-7 sampled at once, split without and with an overlapping frame."""
    tmp = tmp_path_factory.mktemp("merge")
    return {
        "full": _sample_run(tmp / "full", (0, 7, 1)),
        "split": [
            _sample_run(tmp / "split_0", (0, 2, 1)),
            _sample_run(tmp / "split_1", (3, 7, 1)),
        ],
        "overlap": [
            _sample_run(tmp / "overlap_0", (0, 2, 1)),
            _sample_run(tmp / "overlap_1", (2, 7, 1)),
        ],
        "out": tmp.as_posix() + "/",
    }


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in FILE_NAMES
        if not name.startswith("reaction") and not name.endswith("_time")
    ],
)
def test_merge_split_runs_equals_single_run(sampled_runs, name):
    runs = [run + name + ".obj" for run in sampled_runs["split"]]
    link_out = sampled_runs["out"] + f"split_{name}.obj"
    merge_data(runs, link_out)
    assert_sample_object_files(
        link_out, sampled_runs["full"] + name + ".obj", check_for_std=False
    )


@pytest.mark.parametrize(
    "name", ["density_time", "bond_density_time", "reaction_1d", "reaction_time"]
)
def test_merge_overlapping_runs_equals_single_run(sampled_runs, name):
    runs = [run + name + ".obj" for run in sampled_runs["overlap"]]
    link_out = sampled_runs["out"] + f"overlap_{name}.obj"
    merge_data(runs, link_out)
    assert_sample_object_files(
        link_out, sampled_runs["full"] + name + ".obj", check_for_std=False
    )


def test_merge_sets_name_out_and_plots(sampled_runs):
    runs = [run + "molecule_structures.obj" for run in sampled_runs["split"]]
    link_out = sampled_runs["out"] + "merged_structures.obj"
    merge_data(runs, link_out)
    assert load_object(link_out)["input_params"]["name_out"] == (
        sampled_runs["out"] + "merged_structures"
    )
    plot_data(link_out)


def _histogram_run(tmp_path, name, num_frames, num_atoms, hist, mean, std, sems):
    obj = {
        "input_params": {
            "name_out": name,
            "sampler_type": "ChargeSampler",
            "dimension": "Histogram",
            "box": np.ones(3),
        },
        "O": {
            "num_frames": num_frames,
            "num_atoms": num_atoms,
            "mean": mean,
            "hist": np.array(hist, dtype=float),
            "std": std,
            "mean_std": sems[0],
            "hist_std": np.array(sems[1], dtype=float),
            "bin_edges": np.array([0.0, 1.0, 2.0]),
        },
    }
    link = (tmp_path / f"{name}.obj").as_posix()
    save_object(obj, link)
    return link


def test_merge_histogram_statistics(tmp_path):
    # Run 0: values {0, 0, 1} in 1 frame; run 1: values {1, 1, 1, 1, 0, 0} in 3 frames
    run_0 = _histogram_run(
        tmp_path, "run_0", 1, 3, [2, 1], 1 / 3, np.sqrt(2) / 3, (0.3, [0.4, 0.2])
    )
    run_1 = _histogram_run(
        tmp_path,
        "run_1",
        3,
        6,
        [2 / 3, 4 / 3],
        2 / 3,
        np.sqrt(2) / 3,
        (0.6, [0.8, 0.4]),
    )
    link_out = (tmp_path / "merged.obj").as_posix()
    merge_data([run_0, run_1], link_out)
    merged = load_object(link_out)["O"]

    # Values of both runs: five 1s and four 0s in 4 frames
    assert merged["num_frames"] == 4
    assert merged["num_atoms"] == 9
    assert_allclose(merged["hist"], [4 / 4, 5 / 4])
    assert_allclose(merged["mean"], 5 / 9)
    assert_allclose(merged["std"], np.sqrt(5 / 9 - (5 / 9) ** 2))
    # SEMs are propagated with weights num_atoms (mean) and num_frames (hist)
    assert_allclose(merged["mean_std"], np.hypot(3 / 9 * 0.3, 6 / 9 * 0.6))
    assert_allclose(
        merged["hist_std"], [np.hypot(0.4 / 4, 0.8 * 3 / 4), np.hypot(0.2 / 4, 0.3)]
    )
    assert_array_equal(merged["bin_edges"], [0.0, 1.0, 2.0])


def test_merge_rejects_different_input_params(tmp_path):
    run_0 = _histogram_run(tmp_path, "run_0", 1, 1, [1, 0], 0.5, 0.0, (0, [0, 0]))
    run_1 = _histogram_run(tmp_path, "run_1", 1, 1, [1, 0], 0.5, 0.0, (0, [0, 0]))
    obj = load_object(run_1)
    obj["input_params"]["region"] = "Pore"
    save_object(obj, run_1)
    with pytest.raises(ValueError, match="'region' differs"):
        merge_data([run_0, run_1], (tmp_path / "merged.obj").as_posix())


def test_merge_rejects_different_bin_edges(tmp_path):
    run_0 = _histogram_run(tmp_path, "run_0", 1, 1, [1, 0], 0.5, 0.0, (0, [0, 0]))
    run_1 = _histogram_run(tmp_path, "run_1", 1, 1, [1, 0], 0.5, 0.0, (0, [0, 0]))
    obj = load_object(run_1)
    obj["O"]["bin_edges"] = np.array([0.0, 1.5, 3.0])
    save_object(obj, run_1)
    with pytest.raises(ValueError, match="'bin_edges' of identifier 'O' differ"):
        merge_data([run_0, run_1], (tmp_path / "merged.obj").as_posix())


def test_merge_requires_two_files(tmp_path):
    run_0 = _histogram_run(tmp_path, "run_0", 1, 1, [1, 0], 0.5, 0.0, (0, [0, 0]))
    with pytest.raises(ValueError, match="At least two"):
        merge_data([run_0], (tmp_path / "merged.obj").as_posix())


def test_merge_rejects_molecule_structure_without_num_frames(tmp_path):
    obj = load_object(TEST_DATA_DIR / "molecule_structures.obj")
    del obj["num_frames"]
    links = []
    for i in range(2):
        links.append((tmp_path / f"run_{i}.obj").as_posix())
        save_object(obj, links[-1])
    with pytest.raises(ValueError, match="without 'num_frames'"):
        merge_data(links, (tmp_path / "merged.obj").as_posix())
