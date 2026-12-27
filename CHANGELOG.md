# Changelog

All notable changes to `wnirs` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.2.3] - 2026-12-26

### Added
- `wnirs.io.read_snirf`: reads SNIRF files (continuous-wave amplitude data,
  both the numbered `measurementList<k>` and the vector `measurementLists`
  layouts, time stored per sample or as start and step, positions converted
  to millimetres). Short-separation channels come from a BIDS
  `_channels.tsv` sidecar when there is one and from the source-detector
  distance (below 15 mm) otherwise. Stimulus groups become conditions, with
  optional renaming and block durations. Needs `h5py`
  (`pip install "wnirs[snirf]"`). Tests in `tests/test_io_snirf.py`.

## [0.2.2] - 2026-12-21

### Fixed
- `reliability` / ICC curves: a source with a single element (one measure
  rather than a channel map) was skipped, so the curve came back empty. The
  ICC is computed per element, so one element is enough; the three-element
  minimum applied only to map-level statistics. Regression test in
  `tests/test_analysis_icc_single.py`.

## [0.2.1] - 2026-12-18

### Fixed
- `fit_mixed`: with several correlated random effects the optimiser could stop
  where a Cholesky diagonal reached zero, short of the optimum (0.54
  log-likelihood units below `lme4` in one multilevel-VAR equation). It now
  restarts from that boundary and keeps a restart only if the likelihood
  rises. Regression test in `tests/test_analysis_mixed.py`.

## [0.2.0] - 2026-12-18

### Added
- `connectivity(method="partial")`: robust partial correlation that conditions
  each channel pair on the short-separation channels (or other long channels)
  after AR prewhitening with a shared filter, with bisquare down-weighting of
  motion and p-values on effective degrees of freedom. Default connectivity
  outputs are unchanged.
- `granger()`: directed, optionally zero-lag-augmented, multivariate Granger
  causality under the same conditioning.
- Continuous integration on Python 3.10–3.12, with and without the optional
  learning extras.

### Fixed
- Mixed-model fits are robust when random effects dominate: relative Cholesky
  parameters are bounded during optimisation, and the fixed-effect
  cross-product is rebuilt from clipped eigenvalues when cancellation leaves it
  numerically indefinite (stepped-wedge fits with period dummies and random
  slopes no longer raise `LinAlgError`).
- Mixed-model optima now agree across platforms: a derivative-free polish
  after L-BFGS-B is kept only when it raises the likelihood, so fits that
  stopped short on one floating-point path reach the same optimum everywhere.
- The learning tests skip cleanly when `torch` is not installed.

## [0.1.0] - 2026-10-22

### Added
- First public release: device I/O, channel quality control, preprocessing
  (dark level, optical density, TDDR motion repair, MBLL, filtering,
  short-channel regression), AR-IRLS GLM in NumPy and JAX, connectivity,
  reliability and fingerprinting for many-session studies, and a learning
  module with a causal TCN encoder, self-supervised pretraining and streaming
  int8 / ONNX deployment.

[Unreleased]: https://github.com/arahimpourjoungha/wnirs/compare/v0.2.3...HEAD
[0.2.3]: https://github.com/arahimpourjoungha/wnirs/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/arahimpourjoungha/wnirs/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/arahimpourjoungha/wnirs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/arahimpourjoungha/wnirs/compare/6145884...v0.2.0
[0.1.0]: https://github.com/arahimpourjoungha/wnirs/commit/6145884
