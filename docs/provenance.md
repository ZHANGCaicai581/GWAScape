# Source provenance and reproduction scope

The initial local package was prepared on 2026-09-24 and expanded into this GitHub development candidate on 2026-11-16.

- The analysis core comes from `advanced_spatial_trait_pipeline_v3/src/gwas2spatial_v2` in the author workspace.
- Graph-based Morse–Smale utilities come from `src/gwas2spatial`.
- Six existing regression-test files were retained from the V3 suite.
- `source_manifest.json` records the original source-relative locations and SHA-256 hashes before packaging edits. It is a historical provenance manifest, not the current release checksum list.

The core matched-control sampler, diffusion equations, adaptive field inference and regional calculations match the research code inspected during preparation. Packaging adds the `gwascape` public interface, a self-contained synthetic generator, run provenance, resolved config snapshots, input checks, output-overwrite protection and portable cache paths. Plotting replaces NumPy's removed array `ptp` method with `np.ptp`. Tests no longer depend on imports from the parent research workspace.

No study expression matrices, GWAS files, private drafts, result directories or third-party source trees are included. The numerical regression tests and tutorial are included. The source contains a streaming utility, but the general CLI does not route through that engine. Only the calibration utilities needed by retained tests are included from the original simulation package.

## Manuscript reproduction status

| Component | Included here? |
|---|---|
| Core section-level method | Yes |
| Synthetic installation tutorial | Yes |
| Selected numerical regression tests | Yes |
| Full original simulation framework | No |
| Heart, kidney, skin and brain cohort configurations and plotting scripts | No |
| SNP harmonization and MAGMA execution | No |
| Official gsMap benchmark environments and reference resources | No |
| Donor-level aggregation and statistical tests | No |
| Panel-restricted CosMx validation score | No; separate method |

The publication reproduction archive should be prepared separately with versioned scripts, public accessions, data-use conditions and per-run configs. A functioning core package must not be described as reproducing every manuscript figure.

Citation names and manuscript title were transcribed from the author-supplied current manuscript. Repository owner `ZHANGCaicai581` and MIT licensing were explicitly supplied by the author. No manuscript DOI, acceptance status or public software DOI has been inferred.
