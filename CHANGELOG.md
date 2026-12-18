# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `merge_data`: merge the sampler results of multiple consecutive runs into
  one data file.

### Changed

- `Sample` imports OVITO at module level and runs parallel sampling with the `spawn` start method, so `ovito` may now be imported anywhere, including in user scripts.
- `Sample` indentifies molecules and bonds in a vectorized numpy implementation, which increases performance without changing the results.

### Fixed

- Various fixes to `...Sampler` classes, including removing double counting of angels, bond density positioning, and reaction sampling between parallel workers.

## [0.1.0] - 2026-10-27

First public release.

### Added

- `Simulate`: build LAMMPS data files and multi-stage ReaxFF workflows (job
  scripts, image dumps, frozen regions) from GROMACS structures, including
  PoreSim/PoreMS integration.
- `Sample`: bonding-environment based analysis of LAMMPS trajectories with
  molecule structure, charge, angle, bond length, density, bond density, RDF and
  reaction samplers, in serial or parallel.
- `plot_data`, `get_data`, `get_identifiers` and `load_object` for plotting and
  inspecting sampler results.
- Documentation at <https://prokopk.github.io/PoreReax/>.

[0.1.0]: https://github.com/ProkopK/PoreReax/releases/tag/v0.1.0
