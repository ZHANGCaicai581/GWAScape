<div align="center">

# GWAScape

### Mapping trait-associated expression across spatial scales

**GWAS · spatial transcriptomics · tissue graphs · matched gene sets**

[Quick start](#quick-start) · [Documentation](docs/README.md) · [Methods](docs/method.md) · [Citation](#citation)

</div>

GWAScape integrates gene-level association evidence, such as MAGMA results, with spatial transcriptomics to map genetically implicated expression programs within tissue. It combines tissue graphs, diffusion across spatial scales and matched control gene sets to summarize enrichment at individual locations and in prespecified anatomical compartments.

**Private development repository for author review.** The software includes a working analysis pipeline, synthetic tutorial and regression tests. Statistical calibration depends on the analysis setting; a recent regional global-null benchmark identified excess discoveries. Read the [known limitations](docs/limitations.md) before interpreting significance. This repository is the analysis core, not yet a complete reproduction archive for the manuscript.

## What GWAScape provides

- **Multiscale spatial maps:** undiffused and diffused fields, with a selected graph scale at each location.
- **Matched-control inference:** control genes matched on expression and spatial properties, with the scale search repeated for controls.
- **Regional summaries:** scale-adjusted summaries for prespecified annotations; exploratory topological regions.
- **Interpretable outputs:** score contributions, graph diagnostics, CSV tables, plots and run metadata.

## Workflow

![GWAScape workflow: genetic and spatial inputs, weighted fields, graph propagation, matched-null inference, spatial outputs and validation](docs/assets/GWAScape_method_overview.png)

*Overview of the GWAScape analysis. The default implementation uses unsigned gene-level association weights and controls matched on expression and spatial properties; see the [methods](docs/method.md) for details.*

## Quick start

Use a separate environment with **Python 3.10 or newer**. Python 3.12 is the locally tested version for this development candidate. Clone this repository using an account with access, then install:

```bash
git clone https://github.com/ZHANGCaicai581/GWAScape.git
cd GWAScape
python -m venv .venv
source .venv/bin/activate
python -m pip install .
gwascape --version
gwascape demo --output ./gwascape-demo
```

On Windows, use `.venv/Scripts/activate` in the appropriate shell to activate the environment. Dependencies are installed by pip; the demo needs no external dataset, MAGMA executable, GPU or network access after installation. First use may take longer while Numba compiles functions.

The demo creates **144 synthetic locations, 240 genes and 99 matched control sets**, runs the pipeline and exports plots. Open:

```text
gwascape-demo/results/toy/traits/TOY/unsigned/figures/trait_dashboard.png
```

Its small control count is for checking execution, **not scientific validation**. See the [walk-through](docs/quickstart.md) to inspect the generated tables. Choose a new output directory when rerunning the demo.

## Analyze your own data

Start with [the minimal configuration](examples/minimal.yaml). Edit the input paths, trait columns, gene selection and annotation column for your dataset, then run:

```bash
gwascape check --config examples/minimal.yaml
gwascape run --config examples/minimal.yaml
gwascape figures --result-root examples/results/my_section
```

`check` reads and preprocesses the inputs and reports overlap, null resolution and a memory indicator; it does not fit the model or write analysis results. Relative paths resolve from the **YAML file's directory**. Existing results are protected from accidental overwrites by default.

| Input | Required contents |
|---|---|
| Expression | One AnnData `.h5ad` per tissue section; nonnegative counts or unscaled log-normalized expression |
| Coordinates | Numeric, finite coordinates in `adata.obsm["spatial"]` |
| Gene evidence | A CSV per trait with matching gene identifiers, a numeric score and preferably MAGMA gene-level `P` values |
| Regions, optional | Anatomical or cellular labels in `adata.obs`, defined independently of the trait field |
| Images, optional | Precomputed, observation-aligned numeric features; image feature extraction is external |

GWAScape does not run SNP-to-gene analysis or translate gene identifiers across species. Native MAGMA whitespace-delimited output must first be converted to CSV with the chosen gene identifiers. See [input preparation and configuration](docs/usage.md).

## Understand your results

| Question | Output |
|---|---|
| Where is enrichment strongest after searching scales? | `traits/<trait>/unsigned/fields/best_scale_per_spot.csv` |
| What does the continuous field look like at one scale? | `traits/<trait>/unsigned/fields/scale_<m>.csv` |
| Which prespecified regions have stronger scores? | `traits/<trait>/unsigned/regions/region_summary.csv` |
| Which genes contribute to a regional expression score? | `traits/<trait>/unsigned/attribution/top_region_genes.csv` |
| Which settings and versions produced the run? | `config.snapshot.yaml`, `run_metadata.json`, `logs/pipeline.log` |

Read the [output reference](docs/outputs.md) for exact column meanings. MAGMA evidence is **unsigned**: positive and negative fields represent relative enrichment and depletion, not risk-increasing and protective effects. Selected scales count graph steps, not micrometres. Donors, rather than spots, are the biological replication units.

## Documentation

| Start here | Reference |
|---|---|
| [Installation and tutorial](docs/quickstart.md) | [Statistical method](docs/method.md) |
| [Inputs and configuration](docs/usage.md) | [Output tables](docs/outputs.md) |
| [Troubleshooting and memory](docs/faq.md) | [Known limitations and benchmark interpretation](docs/limitations.md) |
| [Contributing](CONTRIBUTING.md) | [Provenance and manuscript reproduction scope](docs/provenance.md) |
| [Local validation](docs/validation.md) | [Release preparation](docs/release.md) |

The public interface is `gwascape`. The internal `gwas2spatial_v2` and `gwas2spatial` namespaces remain available for compatibility with the research code.

## Citation

The associated manuscript is currently unpublished in this repository's metadata:

> Zhang, C., Wang, F. Q., Dang, X. & Cao, C. *GWAScape maps complex traits across spatial scales by integrating GWAS and spatial transcriptomics*. Manuscript in preparation.

Please cite the software version or commit used in your analysis. [CITATION.cff](CITATION.cff) provides machine-readable metadata based on the author-supplied manuscript; no publication DOI is assigned here. Also acknowledge the spatial datasets and upstream GWAS/MAGMA resources used in your analysis.

## Development and support

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

Use [GitHub Issues](https://github.com/ZHANGCaicai581/GWAScape/issues) for reproducible bug reports and feature requests. Include your package version, configuration and a small synthetic example. Do not upload patient data or restricted GWAS files. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

GWAScape is released under the [MIT licence](LICENSE). External datasets and third-party software retain their own licences and access conditions.
