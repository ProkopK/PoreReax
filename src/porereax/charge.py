"""
Module for sampling atomic charges.

The module provides :class:`ChargeSampler` to sample charge histograms of
specified atom structures.
"""

import numpy as np

from porereax.meta_sampler import (
    _ATOM_SAMPLER_INIT_PARAMS,
    AtomSampler,
    FrameData,
    SamplerContext,
    _combine_histogram,
)
from porereax.regions import Region
from porereax.utils import Substitution


@Substitution(params=_ATOM_SAMPLER_INIT_PARAMS)
class ChargeSampler(AtomSampler):
    """
    Sampler class for atomic charges.

    Parameters
    ----------
    %(params)s
    range : tuple
        Range (min, max) for histogram sampling.
    """

    def __init__(
        self,
        name_out: str,
        atoms: list[dict],
        dimension: str,
        region: Region,
        context: SamplerContext,
        range: tuple[float, float],
    ) -> None:
        valid_dimensions = ["Histogram"]
        if not isinstance(dimension, str) or dimension not in valid_dimensions:
            raise ValueError(f"ChargeSampler does not support dimension {dimension}")
        if (
            not isinstance(range, (list, tuple))
            or len(range) != 2
            or range[0] >= range[1]
        ):
            raise ValueError(
                "ChargeSampler requires a 'range' parameter as a list or "
                "tuple of two numbers (min, max) with min < max."
            )
        self._min_range, self._max_range = range
        self._min_range = np.round(self._min_range * 1000)
        self._max_range = np.round(self._max_range * 1000)
        self._range = (self._min_range, self._max_range)
        self._num_bins = int(self._max_range - self._min_range)
        super().__init__(name_out, atoms, dimension, region, context)
        self._input.update(
            {
                "num_bins": self._num_bins,
                "range": range,
            }
        )

        # Setup data
        for identifier in self._molecules:
            hist, bin_edges = np.histogram([], bins=self._num_bins, range=self._range)
            self._data[identifier] = {
                "num_frames": 0,
                "num_atoms": 0,
                "mean_charge": 0.0,
                "hist": hist,
                "std": 0.0,
                "bin_edges": bin_edges,
            }

    def sample(self, data: FrameData) -> None:
        charges = np.round(data.charges * 1000)
        position_mask = self._region(data.positions)
        for identifier in self._molecules:
            mol_mask = data.molecule_mask[identifier] & position_mask
            atom_charges = charges[mol_mask]
            hist, _ = np.histogram(atom_charges, bins=self._num_bins, range=self._range)
            self._data[identifier]["hist"] += hist
            self._data[identifier]["std"] += np.sum((atom_charges / 1000.0) ** 2)
            self._data[identifier]["num_frames"] += 1
            self._data[identifier]["num_atoms"] += atom_charges.shape[0]
            self._data[identifier]["mean_charge"] += np.sum(atom_charges) / 1000.0

    def _combine_identifier(self, identifier: str, data: dict) -> dict:
        combined = _combine_histogram(data, "num_atoms", "mean_charge")
        combined["bin_edges"] = combined["bin_edges"] / 1000.0
        return combined
