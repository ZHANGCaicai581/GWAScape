# Changelog

## 0.1.0.dev0 — development candidate

- Package the existing GWAScape analysis core with a public Python namespace and command-line interface.
- Add `run`, `check`, `demo`, `figures` and `--version`; retain the original `gwascape --config` invocation.
- Add a deterministic synthetic tutorial, input checks, overwrite protection and software provenance per run.
- Make plotting compatible with NumPy 2 by replacing the removed array `ptp` method.
- Document input preparation, output semantics, memory requirements and known statistical limitations.
- Add the MIT licence, citation metadata, contribution guidance and automated checks.

This release does not change the matched-control sampling, diffusion or scale-selection equations. It is not a fix for the regional calibration issue described in `docs/limitations.md`.
