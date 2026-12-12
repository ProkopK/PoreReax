"""
Module for sampling bond lengths and bond orders.

The module provides :class:`BondLengthSampler` to sample bond length
histograms (in Angstroms) or ReaxFF bond order histograms for specified bonds.
"""

import numpy as np

import porereax.utils as utils
from porereax.meta_sampler import (
    _BOND_SAMPLER_INIT_PARAMS,
    BondSampler,
    FrameData,
    SamplerContext,
    _combine_histogram,
)
from porereax.regions import Region
from porereax.utils import Substitution


@Substitution(params=_BOND_SAMPLER_INIT_PARAMS)
class BondLengthSampler(BondSampler):
    """
    Sampler class for bond lengths and bond orders.

    Parameters
    ----------
    %(params)s
    num_bins : int
        Number of bins for histogram sampling.
    range : tuple
        Range (min, max) for histogram sampling.
    """

    def __init__(
        self,
        name_out: str,
        bonds: list[dict],
        dimension: str,
        region: Region,
        context: SamplerContext,
        num_bins: int,
        range: tuple[float, float],
    ) -> None:
        valid_dimensions = ["Bond Length", "Bond Order"]
        if not isinstance(dimension, str) or dimension not in valid_dimensions:
            raise ValueError(
                f"BondLengthSampler does not support dimension {dimension}"
            )
        if not isinstance(num_bins, (int)) or num_bins <= 0:
            raise ValueError(
                "BondLengthSampler requires a positive integer 'num_bins' parameter."
            )
        if (
            not isinstance(range, (list, tuple))
            or len(range) != 2
            or range[0] >= range[1]
        ):
            raise ValueError(
                "BondLengthSampler requires a 'range' parameter as a list or "
                "tuple of two numbers (min, max) with min < max."
            )
        self._num_bins = num_bins
        self._range = range
        super().__init__(name_out, bonds, dimension, region, context)
        self._input.update(
            {
                "num_bins": num_bins,
                "range": range,
            }
        )

        # Setup data
        for identifier in self._bonds:
            hist, bin_edges = np.histogram([], bins=self._num_bins, range=self._range)
            self._data[identifier] = {
                "num_frames": 0,
                "num_bonds": 0,
                "mean": 0.0,
                "std": 0.0,
                "hist": hist,
                "bin_edges": bin_edges,
            }

    def sample(self, data: FrameData) -> None:
        bond_topology = data.bond_topology
        position_mask = self._region(data.positions)
        for identifier in self._bonds:
            b_mask = (
                data.bond_mask[identifier]
                & position_mask[bond_topology[:, 0]]
                & position_mask[bond_topology[:, 1]]
            )
            bonds = bond_topology[b_mask]
            position = data.positions[bonds]

            if self._dimension == "Bond Length":
                bond_lengths = np.linalg.norm(
                    utils.min_image_convention(
                        position[:, 0, :] - position[:, 1, :], self._box
                    ),
                    axis=1,
                )
                hist, _ = np.histogram(
                    bond_lengths, bins=self._num_bins, range=self._range
                )
                mean = np.sum(bond_lengths)
                std = np.sum(bond_lengths**2)
            elif self._dimension == "Bond Order":
                particle_bonds = data.frame.particles.bonds
                bond_orders = (
                    np.asarray(particle_bonds["Bond Order"])
                    if "Bond Order" in particle_bonds
                    else np.zeros(particle_bonds.count)
                )
                bond_order = bond_orders[b_mask]
                hist, _ = np.histogram(
                    bond_order, bins=self._num_bins, range=self._range
                )
                mean = np.sum(bond_order)
                std = np.sum(bond_order**2)
            self._data[identifier]["hist"] += hist
            self._data[identifier]["mean"] += mean
            self._data[identifier]["std"] += std
            self._data[identifier]["num_frames"] += 1
            self._data[identifier]["num_bonds"] += bonds.shape[0]

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        combined = _combine_histogram(data, "num_bonds", "mean")
        if combined["num_bonds"] == 0:
            combined["mean"] = 0.0
        return combined
