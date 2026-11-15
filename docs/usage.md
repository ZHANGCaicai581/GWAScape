# Inputs and configuration

## Expression and coordinates

Provide one AnnData `.h5ad` file per tissue section. Observations represent spots, bins or segmented cells; genes are columns. Store finite numeric coordinates in `obsm["spatial"]`. Observation identifiers and the selected gene identifiers must be nonempty and unique; gene uniqueness is checked after uppercasing. Align extra features by observation identifiers.

Use nonnegative counts or unscaled log-normalized expression. By default, counts are normalized to 10,000 per observation and log1p transformed. For already log-normalized data, set `inputs.normalize_expression: false`. Set `expression_layer: counts` to use `adata.layers["counts"]`, `expression_layer: raw` for `adata.raw`, or null for `adata.X`. A gene-name column is read from the selected matrix's `var`, including `raw.var` when using raw.

```yaml
inputs:
  adata: ../data/section.h5ad
  spatial_key: spatial
  expression_layer: counts
  gene_name_column: gene_symbol
  normalize_expression: true
```

If symbols are already in `var_names`, omit `gene_name_column`. Resolve duplicated symbols upstream using a documented policy. GWAScape uppercases names but performs no identifier conversion, orthologue mapping, QC filtering, batch correction or imputation. Analyze separate sections independently; concatenating coordinates does not define an appropriate between-section graph.

## Gene-level association tables

Supply a CSV for each trait. The pipeline reads CSV, not native whitespace-delimited MAGMA output and not SNP-level GWAS statistics. Example columns:

```csv
SYMBOL,ZSTAT,P
GENE_A,4.2,0.00001
GENE_B,2.8,0.002
GENE_C,1.6,0.05
```

Set `gene_col`, `score_col` and `p_col` to the actual column names. A finite numeric score is required even when weighting by P. Prefer complete gene-level P values in [0,1]. Zero is clipped to 1e-300 for numerical handling. If no P column is supplied, recognizable P column names are detected; without usable P values, absolute scores are used. Do not mix available and missing P values: the input check rejects this ambiguity. Explicit `unsigned_weight_mode: abs_score` selects absolute score weighting.

Genes are ranked by unsigned evidence, duplicate association identifiers retain the strongest row, and `top_n` is applied **before** intersecting the measured panel. `min_overlap` applies after intersection. No gene-level significance threshold is imposed. Changing `top_n` changes the program being tested; report the retained number and selection rule.

MAGMA Z statistics are not signed disease effects. Keep `use_unsigned_scores: true` and `use_signed_scores: false` for ordinary MAGMA analyses. The legacy signed view is not a way to infer protective versus risk-increasing programs.

## Essential settings

Use [minimal.yaml](../examples/minimal.yaml) for one trait or [pipeline.template.yaml](../examples/pipeline.template.yaml) to expose more settings. The examples use 10,000 controls; this is a starting value, not a calibration guarantee. The exact same B controls and score transformations are used across scales.

| Setting | Purpose |
|---|---|
| `pipeline.sample_name`, `output_dir` | Name and location of results; choose a fresh destination |
| `null_model.n_samples`, `seed` | Monte Carlo resolution and reproducibility |
| `null_model.feature_match_k` | Candidate neighbours per trait gene in matching-feature space |
| `null_model.match_on` | Expression/spatial properties used for matching |
| `null_model.match_trait_correlation` | Include correlation to the retained trait program |
| `graph.weights` | Spatial, expression and image graph contributions |
| `graph.exclude_trait_genes_from_expression` | Attempt to exclude trait genes before expression feature selection |
| `field.scales` | Candidate nonnegative diffusion steps; 0 is unsmoothed |
| `field.score_adjustment_covariates` | Prespecified `obs` covariates applied to observed and control scores |
| `regions.annotation_columns` | Prespecified region labels in `obs`; [] means none |
| `regions.cross_scale_region_correction` | Add regional tests that repeat scale selection in controls |
| `topology.enabled` | Add exploratory regions derived from the field |

Set the image weight to 0 when image features are disabled. The general graph builder computes an expression embedding even when its fusion weight is 0; its gene/PCA requirements still apply. A spatial-only fused graph uses weights `{spatial: 1.0, expression: 0.0, image: 0.0}`. Check `graph_summary.json` to confirm whether trait exclusion was actually applied: too few remaining genes cause the expression embedding to use the full panel.

The legacy `n_bins` setting is retained in the config but does not control the current nearest-neighbour feature matcher. `control_mode` is also retained for compatibility and does not select an alternate inference engine. Changing these legacy fields is not a validated methodological ablation.

## Run and preserve provenance

```bash
gwascape check --config analysis.yaml
gwascape run --config analysis.yaml
gwascape figures --result-root results/my_section
```

All relative paths resolve against the YAML location. The input check loads and normalizes expression in memory but does not save altered inputs. New runs save the original YAML, a resolved snapshot and dependency versions. Keep data accessions, input checksums, the software commit and a copy of the environment alongside your results. Figure generation still requires the original input data at the recorded paths.

The native CLI is a materialized-control implementation; consult [memory guidance](faq.md) before running large datasets. No single configuration reproduces all manuscript cohorts. Donor aggregation and downstream biological tests require their own prespecified analysis scripts.
