# Installation and first analysis

## Install

Use Python 3.10 or newer in a new virtual environment. Python 3.12 on macOS is the locally tested configuration; see [validation](validation.md). A CPU is sufficient. A GPU is not used by the core pipeline.

From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
gwascape --version
gwascape --help
```

Use `python -m pip install -e ".[dev]"` instead for development. `python -m gwascape` is equivalent to the `gwascape` command and is useful if your shell cannot find the entry point. This candidate has not been uploaded to PyPI; install from this repository or its built wheel.

## Run the complete tutorial

```bash
gwascape demo --output ./gwascape-demo
```

The seeded generator creates a 12 × 12 grid, 240 synthetic genes and a spatial expression program affecting 16 genes. The gene-evidence table is synthetic. No individual-level data are used. The analysis uses 99 matched control sets and scales 0, 1, 2 and 4. These parameters keep the tutorial small; they do not reproduce the manuscript simulations.

Outputs are under `gwascape-demo/results/toy`. First use includes Numba compilation, so the first run may be slower. See `traits/TOY/unsigned/figures/trait_dashboard.png` for the dashboard.

To inspect each stage separately, use a new directory:

```bash
gwascape demo --output ./tutorial-stepwise --prepare-only
gwascape check --config ./tutorial-stepwise/toy.yaml
gwascape run --config ./tutorial-stepwise/toy.yaml
gwascape figures --result-root ./tutorial-stepwise/results/toy
```

The demo refuses a nonempty destination. `run` refuses an existing nonempty result directory unless `pipeline.overwrite: true` is explicitly configured. Prefer a fresh output path for each analysis; overwrite mode rewrites matching files but does not clean obsolete files.

## Read the spatial map

```python
from pathlib import Path
import pandas as pd

root = Path("gwascape-demo/results/toy")
spots = pd.read_csv(root / "traits/TOY/unsigned/fields/best_scale_per_spot.csv")
print(spots[["barcode", "best_z", "best_scale", "best_p", "best_q"]].head())

regions = pd.read_csv(root / "traits/TOY/unsigned/regions/region_summary.csv")
annotations = regions.query("region_type == 'annotation' and scale_corrected == 1")
print(annotations[["region_label", "mean_z", "region_best_scale_pos",
                   "region_p_cross_scale_pos", "region_q_cross_scale_pos"]])
```

`best_z` is the maximum standardized enrichment across configured scales. `best_q` applies BH correction to the corresponding scale-adjusted empirical probabilities within this trait, section, score view and tail. With 99 controls, the smallest empirical probability is 0.01; a lack of significant spots in this tutorial is not an installation failure.

## Use Python directly

```python
import gwascape

print(gwascape.__version__)
gwascape.run("path/to/config.yaml")
```

The API saves results and returns `None`. Configuration classes and lower-level functions remain in `gwas2spatial_v2`; they are research interfaces and may change during development.
