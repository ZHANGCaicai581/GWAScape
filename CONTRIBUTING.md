# Contributing to GWAScape

Thank you for helping improve the software and its scientific reproducibility.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest -q
```

Keep changes focused. The public CLI is in `src/gwascape`; numerical routines remain in `src/gwas2spatial_v2` and `src/gwas2spatial` for research compatibility. Use a new output directory for demo runs.

## Report a problem

Use the bug-report template with the version/commit, operating system, dependency versions, exact command, sanitized configuration, traceback and a small synthetic reproducer. Do not upload personal, clinical or access-restricted data. Provide dataset accession identifiers instead of private files.

## Propose a method change

Describe which statistic, null model or interpretation changes and why. Preserve observed/null symmetry and the stated multiplicity family. Add tests that check a mathematical property, an independently computed expected result or a realistic failure case. An implementation test alone is not evidence of statistical calibration.

Keep negative and inconclusive benchmark results visible. State biological replication units, comparison settings and uncertainty. Separate runtime refactors from changes to inference where possible, and record output changes in `CHANGELOG.md`.

## Review

A pull request should explain the problem, resulting behavior and validation. Avoid committing generated data, notebook outputs, tokens, local environments or large binary results. Contributions are provided under the repository's MIT licence. Be respectful and specific in scientific and code discussions.
