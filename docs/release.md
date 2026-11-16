# Release preparation

The development repository is **[ZHANGCaicai581/GWAScape](https://github.com/ZHANGCaicai581/GWAScape)**, created as **private** on 2026-11-16 at the author's request. The code uses the MIT licence. No public release, software DOI or PyPI publication has been made.

## Contents ready for review

The release includes the analysis core, public CLI, synthetic demo, documentation, citation metadata, MIT licence, regression tests, issue templates and a CI workflow. Data, generated analyses, virtual environments, manuscript drafts and local caches are excluded from the source archive.

## Review before a public release

The author has chosen private visibility while reviewing the code and documentation. Retain that visibility until the author explicitly requests public access. Use ordinary commits for updates; do not force-push over other contributors' work. The Actions page records hosted tests, independently of the local validation report.

Before a public release, review citation authorship and development-status wording, confirm the visible files contain no restricted inputs, and retain the known-limitations note. The author has selected MIT licensing. No additional licence decision is pending.

For a citable version, publish a reviewed Git tag and archive that exact version in a repository such as Zenodo. Add the real DOI only after it has been assigned. Keep source, version metadata, release notes and archival record consistent. PyPI publication is a separate action; this candidate is not uploaded to PyPI.

## Build locally

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
```

Install the wheel in an isolated environment and run the synthetic demo outside the source directory. See [validation](validation.md) for the checks actually completed for this candidate.
