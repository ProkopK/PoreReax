"""
Module for merging sampler results of multiple simulation runs.

The module provides :func:`merge_data`, which combines the ``.obj`` files of
the same sampler from consecutive LAMMPS runs (e.g. ``run_0``, ``run_1``, ...)
into a single ``.obj`` file, as if the runs had been sampled as one
trajectory.
"""

import os

import numpy as np

from porereax.utils import load_object, save_object

_COUNT_KEYS = {
    "ChargeSampler": "num_atoms",
    "AngleSampler": "num_angles",
    "BondLengthSampler": "num_bonds",
}
_DENSITY_SAMPLERS = ("DensitySampler", "BondDensitySampler", "ReactionSampler")
_EDGE_KEYS = ("bin_edges", "x_edges", "y_edges")
# Input parameters that may legitimately differ between runs
_IGNORED_INPUT_PARAMS = ("name_out", "box", "system_properties")


def _weighted_mean(values, weights):
    """Weighted mean over runs, skipping runs with zero weight."""
    weights = np.asarray(weights, dtype=float)
    valid = weights > 0
    values = np.asarray(values, dtype=float)[valid]
    weights = weights[valid] / weights[valid].sum()
    return np.tensordot(weights, values, axes=1)


def _propagate_sem(sems, weights):
    """Propagate per-run standard errors of a weighted mean over runs."""
    weights = np.asarray(weights, dtype=float)
    valid = weights > 0
    sems = np.asarray(sems, dtype=float)[valid]
    weights = weights[valid] / weights[valid].sum()
    return np.sqrt(np.tensordot(weights**2, sems**2, axes=1))


def _merge_histogram(runs: list, count_key: str) -> dict:
    """Merge charge, angle or bond length data of one identifier."""
    frames = np.array([run["num_frames"] for run in runs])
    counts = np.array([run[count_key] for run in runs])
    merged = {"num_frames": frames.sum(), count_key: counts.sum()}

    if frames.sum() > 0:
        merged["hist"] = _weighted_mean([run["hist"] for run in runs], frames)
        merged["hist_std"] = _propagate_sem([run["hist_std"] for run in runs], frames)
    else:
        merged["hist"] = runs[0]["hist"]
        merged["hist_std"] = runs[0]["hist_std"]

    if counts.sum() > 0:
        means = np.array([run["mean"] for run in runs])
        stds = np.array([run["std"] for run in runs])
        mean = _weighted_mean(means, counts)
        second_moment = _weighted_mean(stds**2 + means**2, counts)
        merged["mean"] = mean
        merged["std"] = np.sqrt(max(second_moment - mean**2, 0.0))
        merged["mean_std"] = _propagate_sem([run["mean_std"] for run in runs], counts)
    else:
        merged["mean"] = runs[0]["mean"]
        merged["std"] = runs[0]["std"]
        merged["mean_std"] = runs[0]["mean_std"]

    merged["bin_edges"] = runs[0]["bin_edges"]
    return merged


def _merge_density(runs: list, dimension: str, sampler_type: str) -> dict:
    """Merge density, bond density or reaction data of one identifier."""
    if dimension == "Time":
        # Consecutive runs share their boundary frame, so it is dropped from all
        # but the first run. Reaction time series hold one value per transition
        # between frames and therefore contain no duplicate.
        drop = sampler_type != "ReactionSampler"
        densities = [runs[0]["densities"]] + [
            run["densities"][1:] if drop else run["densities"] for run in runs[1:]
        ]
        densities = np.concatenate(densities)
        return {"densities": densities, "num_frames": len(densities)}

    frames = np.array([run["num_frames"] for run in runs])
    merged = {"num_frames": frames.sum()}
    if frames.sum() > 0:
        merged["hist"] = _weighted_mean([run["hist"] for run in runs], frames)
        merged["hist_std"] = _propagate_sem([run["hist_std"] for run in runs], frames)
    else:
        merged["hist"] = runs[0]["hist"]
        merged["hist_std"] = runs[0]["hist_std"]
    for key in (*_EDGE_KEYS, "direction"):
        if key in runs[0]:
            merged[key] = runs[0][key]
    return merged


def _merge_rdf(runs: list, boxes: list) -> dict:
    """Merge RDF data of one identifier."""
    frames = np.array([run["num_frames"] for run in runs])
    atoms_A = np.array([run["num_atoms_A"] for run in runs])
    atoms_B = np.array([run["num_atoms_B"] for run in runs])
    merged = {
        "num_frames": frames.sum(),
        "num_atoms_A": atoms_A.sum(),
        "num_atoms_B": atoms_B.sum(),
    }

    # Weight of each run in the g(r) normalisation, see the module docstring
    with np.errstate(divide="ignore", invalid="ignore"):
        rdf_weights = np.where(
            frames > 0, atoms_A * atoms_B / (frames * np.prod(boxes, axis=1)), 0.0
        )
    if rdf_weights.sum() > 0:
        merged["hist"] = _weighted_mean([run["hist"] for run in runs], rdf_weights)
        merged["hist_std"] = _propagate_sem(
            [run["hist_std"] for run in runs], rdf_weights
        )
    else:
        merged["hist"] = runs[0]["hist"]
        merged["hist_std"] = runs[0]["hist_std"]
    merged["hist_raw"] = (
        _weighted_mean([run["hist_raw"] for run in runs], frames)
        if frames.sum() > 0
        else runs[0]["hist_raw"]
    )
    merged["bin_edges"] = runs[0]["bin_edges"]
    return merged


def _merge_molecule_structure(objects: list) -> dict:
    """Merge the per-atom structure counts of molecule structure data."""
    if any("num_frames" not in obj for obj in objects):
        raise ValueError(
            "Molecule structure data without 'num_frames' cannot be merged. "
            "Re-run the analysis with the current PoreReax version."
        )
    frames = np.array([obj["num_frames"] for obj in objects])
    merged = {"num_frames": frames.sum()}
    for atom in _identifiers(objects[0]):
        structures = dict.fromkeys(s for obj in objects for s in obj[atom])
        counts = {
            structure: float(
                _weighted_mean(
                    [obj[atom].get(structure, 0.0) for obj in objects], frames
                )
            )
            for structure in structures
        }
        merged[atom] = dict(sorted(counts.items(), key=lambda i: i[1], reverse=True))
    return merged


def _identifiers(obj: dict) -> list:
    """Identifiers of a sampler object, without metadata keys."""
    return [key for key in obj if key not in ("input_params", "num_frames")]


def _check_compatible(objects: list, link_data: list):
    """Raise a ValueError if the sampler objects cannot be merged."""
    reference = objects[0]["input_params"]
    for obj, link in zip(objects[1:], link_data[1:], strict=True):
        params = obj["input_params"]
        for key in reference.keys() | params.keys():
            if key in _IGNORED_INPUT_PARAMS:
                continue
            if reference.get(key) != params.get(key):
                raise ValueError(
                    f"Cannot merge '{link}' with '{link_data[0]}': input parameter "
                    f"'{key}' differs ({params.get(key)} vs. {reference.get(key)})."
                )
        if set(_identifiers(obj)) != set(_identifiers(objects[0])):
            raise ValueError(
                f"Cannot merge '{link}' with '{link_data[0]}': the identifiers differ."
            )
        if reference["sampler_type"] == "MoleculeStructureSampler":
            continue
        for identifier in _identifiers(obj):
            for key in _EDGE_KEYS:
                if key in obj[identifier] and not np.allclose(
                    obj[identifier][key], objects[0][identifier][key]
                ):
                    raise ValueError(
                        f"Cannot merge '{link}' with '{link_data[0]}': '{key}' of "
                        f"identifier '{identifier}' differ (e.g. because the box "
                        "size changed between the runs)."
                    )


def merge_data(link_data: list[str], link_out: str) -> None:
    """
    Merge the sampler results of multiple consecutive simulation runs into a
    single ``.obj`` file.

    All files must come from the same sampler setup (sampler type, atoms,
    bonds, dimension, region, number of bins, ...), only applied to different
    runs. They are merged in the given order, which matters for time series.
    See the module documentation for how each quantity is merged.

    Example
    -------
    >>> merge_data(
    ...     ["run_0_density_time.obj", "run_1_density_time.obj"],
    ...     "density_time.obj",
    ... )

    Parameters
    ----------
    link_data : list
        Paths to the data files created by a sampler instance, one per run,
        in chronological order.
    link_out : str
        Path of the merged data file.
    """
    if len(link_data) < 2:
        raise ValueError("At least two data files are required for merging.")
    objects = [load_object(link) for link in link_data]
    _check_compatible(objects, link_data)

    input_params = dict(objects[0]["input_params"])
    input_params["name_out"] = os.path.splitext(link_out)[0]
    sampler_type = input_params["sampler_type"]

    if sampler_type == "MoleculeStructureSampler":
        merged = _merge_molecule_structure(objects)
        merged["input_params"] = input_params
        save_object(merged, link_out)
        return

    merged = {"input_params": input_params}
    for identifier in _identifiers(objects[0]):
        runs = [obj[identifier] for obj in objects]
        if sampler_type in _COUNT_KEYS:
            merged[identifier] = _merge_histogram(runs, _COUNT_KEYS[sampler_type])
        elif sampler_type in _DENSITY_SAMPLERS:
            merged[identifier] = _merge_density(
                runs, input_params["dimension"], sampler_type
            )
        elif sampler_type == "RdfSampler":
            boxes = [obj["input_params"]["box"] for obj in objects]
            merged[identifier] = _merge_rdf(runs, boxes)
        else:
            raise NotImplementedError(
                f"Merging is not implemented for sampler type {sampler_type}."
            )
    save_object(merged, link_out)
