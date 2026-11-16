# Validation of the development candidate

Validated on **2026-11-16**, using **Python 3.12.2 on macOS arm64** in a newly created virtual environment, with dependencies installed from the package index. Exact installed dependency versions are recorded in [tested-environment.txt](tested-environment.txt). This is a reference environment, not a cross-platform lockfile.

| Check | Observed result |
|---|---|
| Clean dependency and package installation | Passed |
| Dependency consistency (`pip check`) | Passed |
| Existing numerical regression tests | 15 passed |
| Public CLI, input validation, provenance and overwrite tests | 17 passed |
| Total automated tests | **32 passed** |
| Editable package installation and CLI version | Passed |
| Wheel and source-distribution build | Passed |
| Non-editable wheel installation | Passed |
| Complete wheel demo outside the source directory | Passed |
| Exported demo verification | 144 observations, 2 adaptive annotation summaries, 9 nonempty PNGs |
| Local Markdown file-link validation | No missing targets |
| Source-file screening | No matches for tested credential patterns or author-workspace absolute paths |

The wheel demo imported from the environment's `site-packages`, not the checkout. It generated synthetic inputs, ran the analysis and exported figures. Observation identifiers, candidate scales, finite fields and probability bounds were checked from exported tables. The demo uses 99 controls and is not a scientific benchmark.

Nonfatal warnings included an upstream AnnData/Pandas deprecation and Scanpy's deprecated `use_highly_variable` PCA argument. Intentional invalid-ID tests also produced expected AnnData duplicate-name warnings. These did not prevent completion.

The GitHub Actions workflow is prepared for Python 3.10 and 3.12 on Linux. See [GitHub Actions](https://github.com/ZHANGCaicai581/GWAScape/actions) for hosted execution results; the table above records local validation. Windows and other Python versions have not been tested locally. No claim of reproducing all manuscript results or resolving the regional calibration issue follows from these software checks; see [limitations](limitations.md).
