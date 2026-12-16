# Changelog

## Unreleased

* README: PyPI, Python version, CI and license badges.
* README and CITATION.cff: reference to the research paper and how the package maps
  to it.
* README and CITATION.cff: link to the open benchmark on GitHub and Zenodo
  (https://doi.org/10.5281/zenodo.25309285).

## 0.1.0 (2026-12-15)

First version.

* `compare`: decision-level comparison of two tables (category, flag and amount
  decisions; composite and renamed keys; keys present on one side only).
* `reconcile`: row counts, distinct keys, totals within a relative tolerance, nulls.
* `random_sample` and `boundary_sample` (closest to decision thresholds, spread
  across blocks).
* Calculators: `detection_probability`, `sample_size_for_detection`,
  `optimal_random_sample`, `required_advantage`, `expected_gain`.
* Command line `decision-diff` with `compare`, `sample`, `sample-size`, `optimal` and
  `threshold`; `--fail-on-change` and GitHub job summary for CI.
