# Changelog

All notable changes to this package are listed here, the newest version first.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

Versions are numbered `major.minor.patch`. As long as the major version is 0,
a new minor version may change the behaviour or the API in incompatible ways.
Such changes are listed under "Changed" or "Removed". A patch version only fixes
bugs.

## Unreleased

This will become version 0.1.0, the first release.

### Added

- `ChainLadder`: chain ladder as weighted least squares on triangles in long
  format, as scikit-learn estimator.
  - Variance exponent `alpha`, the latest `last_n` diagonals, and weights per
    link ratio through `sample_weight`.
  - Many triangles in one frame with `group_by`, and origin periods longer than
    development periods with `origin_length`.
  - Standard errors of Mack (1993, 1999) for cells, ultimates and reserves, per
    origin period and in total.
  - `predict`, `predict_development`, `predict_ultimate` and `predict_cashflow`.
  - Factors by judgement or from another model with `factors`.
- Smoothing of development factors: `WhittakerHenderson` and `ExponentialDecay`.
  By default, `WhittakerHenderson` smooths little (`lamb=0.03`) and leaves the
  factors of the first two origin periods as estimated (`start_dev="auto"`).
- Tail factors: `Tail`, as a number or estimated by a curve, with its
  uncertainty.
- Model selection with scikit-learn: the splitter `DiagonalSplit` and
  `make_scorer`. For groups that end at different valuation dates,
  `DiagonalSplit(diagonals=...)` chooses between the same valuation dates for
  all groups and diagonals counted per group.
- Helper functions for triangles in long format: `validate_triangle`,
  `triangle_summary`, `to_wide`, `to_long`, `to_cumulative`, `to_incremental`
  and `link_ratios`.
- Data sets of Mack (1993): `datasets.load_taylor_ashe` and
  `datasets.load_mortgage`.
- Type annotations for the whole public API (`py.typed`).
