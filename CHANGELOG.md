# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Versioning rule

- The version lives in three places: `gtfs2emis-py/pyproject.toml`
  (`[project].version`), `gtfs2emis_py.__version__` and the Sphinx `version` in
  `gtfs2emis-py/docs/conf.py`. All three move in the same commit;
  `tests/test_version.py` fails when any of them disagree.
- A release is the pair of that commit and an annotated `vX.Y.Z` tag. The
  `Release` workflow builds the sdist and wheel from the tag, smoke-tests the
  wheel in a clean environment and uploads the artifacts.
- While the major version is 0, a minor bump (`0.y.z` → `0.(y+1).0`) may carry
  breaking changes; a patch bump is fixes only. The first stable release is
  `1.0.0`.
- Entries are written for users: what changed and why it matters, not which
  internal task closed.

## [Unreleased]

## [0.1.1] - 2026-12-07

### Added

- Beginner tutorial path `notebooks/basic_introduction/`: three executed
  notebooks that explain GTFS from zero — what a feed is made of, the tables of
  a real feed with route, stop and trip maps and a service-calendar heatmap, and
  the stop-to-stop journey table with a one-trip journey map and speed profile.
- `CONTRIBUTING.md` with the contributor install and workflow.

### Changed

- The README install section recommends one method per audience: `pip install`
  for users, locked `uv` for contributors, and conda as a subsection that
  installs with pip.
- Tutorial charts export committed PNG previews, so the notebooks read on GitHub
  without running them; each interactive figure stays one uncommented line away.
- The `notebooks` extra pins `plotly` and `kaleido` for figure rendering.

### Fixed

- Tutorial data paths resolve from the notebook location, so opening a notebook
  in Jupyter and running `notebooks/execute.py` both find the bundled feeds.

## [0.1.0] - 2026-11-21

### Added

- GTFS reader wrapper with structural validation, ID normalisation, typed
  errors and a tri-state "not checked" result (`read_gtfs`, `validate_gtfs`,
  `GtfsFeed`).
- Trajectory interpolation (`build_transport_table`): geodesic densification,
  monotonic stop snapping, service-day seconds and optional timezone-aware
  timestamps, emitting the frozen transport-model schema.
- Fleet schema and validation (`load_fleet`) for average and per-vehicle
  tables across the four EF models.
- EF tables: the EMEP/EEA table ships as Parquet with a manifest and CC-BY
  licence; CETESB, EMFAC and MOVES are fetched from their original pinned
  upstream `.rda` URLs, converted with the optional `data` extra, and verified
  by SHA-256 and content hash. The code is MIT; data terms are recorded per
  source in the packaged `data/ef/manifest.json` and `data/ef/LICENSES/`.
- Unit boundary helpers and the per-pollutant unit registry.
- `transport_model()` public entry point with R's speed defaults, route-type and
  service selection, and typed `TransportModel` / `TransportManifest` results;
  on-disk runs write per-shape GeoParquet with a resumable manifest.
- Per-shape Parquet/GeoParquet writer (`write_transport_output`) with atomic
  writes, URL-quoted shape ids, resume validation and a JSON-Schema-validated
  manifest.
- Emission-factor lookups for CETESB (`ef_brazil_cetesb`), EMEP/EEA
  (`ef_europe_emep`, 7 of 20 `Function_ID` families evaluable from the R reference; the rest are upstream-aborted), EMFAC2017
  (`ef_usa_emfac`) and MOVES3 (`ef_usa_moves`).
- `emission_model()` public entry point with `multiply_ef()` arithmetic, hot-exhaust
  dispatch for all five EF models, per-vehicle fleet groups, typed
  `EmissionResult` with `to_long()` / `to_frame()` and aliases.
- Wear integration: `process="tyre"|"brake"|"road"` routes through the EMEP wear
  port, keeps hot exhaust separate, and reports grams per process and species.
  On-disk output: `write_emission_output()` reuses the transport writer's atomic
  shape files, URL-quoted names and resume checks, with a JSON-Schema-validated
  manifest and per-file SHA-256.
- Analysis helpers: `emis_summary()` by pollutant/process/time/vehicle and
  `emis_grid()` length-weighted grid allocation with conservation and CRS
  checks; `EmissionResult.from_long()` for round-trips.
- End-to-end integration tests on the bundled Curitiba, Dublin and Detroit feeds
  with exact totals pinned for regression detection.
- Benchmarks for speed adjustment, EMEP lookup, emission arithmetic and the
  loky map, with a CI budget gate and `docs/performance.md`.
- Sphinx documentation (`docs/conf.py`, MyST guides, autodoc API reference) with
  a warning-free CI build.
- Jupyter tutorials for getting started, fleets, EF lookups and wear, executed
  by `notebooks/execute.py` in CI.

### Notes

- Exact numerical parity with `gtfs2emis` 0.1.2 at commit `0dbca7d` for transport
  and emission outputs. Timestamp columns are a recorded structural divergence:
  the pinned R release's `adjust_speed()` carries a bug fixed later upstream, so
  this port implements the documented construction from `service_date` and
  `cumtime` rather than reproducing the old behaviour.
- The wheel carries the EMEP/EEA table only. CETESB, EMFAC and MOVES are fetched on
  demand with `load_ef_table(name, fetch=True)` and verified against the pinned URL
  and SHA-256 recorded in the manifest.
- Bus-only hot exhaust plus the EMEP tyre, brake and road wear processes. Rail, cold
  start, evaporative emissions, resuspension, uncertainty and a command-line
  interface are out of scope.
