# Troubleshooting and practical questions

## `gwascape` is not found

Activate the environment used for installation, or run `python -m gwascape --help`. Avoid mixing the system Python, another environment's pip and a different command entry point.

## How much memory is required?

The general CLI retains control fields across scales. One float64 matrix costs `8 × B × n` bytes for B controls and n observations. With 10,000 controls and 50,000 observations, **one matrix is about 3.73 GiB**; multiple matrices and scales can require substantially more. Expression, graph and plotting memory are additional.

Use `gwascape check` to see the size of one control matrix. A low-control pilot is useful for checking data and resources, not for final significance. For high-resolution datasets, use a separately validated streaming research workflow or sufficient RAM; there is no `--streaming` option in this CLI. Do not silently reduce controls or merge donors merely to fit memory.

## There are too few overlapping genes

Check gene symbols versus Ensembl/Entrez IDs, species, annotation version, column names and whether rank truncation occurred before panel intersection. The tool uppercases identifiers but does not map between identifier systems. Select `inputs.gene_name_column` when the appropriate symbols are in `adata.var`. Resolve duplicated symbols explicitly before running.

## There are too few control genes

Matched sets require at least as many eligible non-trait genes as trait genes, and at least `min_controls_per_set`. Very restricted panels may not support the full method. Reducing `min_overlap` does not create valid controls or establish calibration.

## My input is already normalized

Set `inputs.normalize_expression: false` for unscaled log-normalized expression. For raw counts in a layer, set `expression_layer: counts`; for raw counts in `adata.raw`, use `expression_layer: raw`. Do not normalize/log-transform twice or supply negative, gene-scaled residuals as expression.

## The result folder already exists

Use a new sample name or output path. `pipeline.overwrite: true` is an explicit opt-in to rewrite matching files; it does not delete older files that are absent from the new configuration. A new directory is preferable for traceable analyses.

## Figure generation cannot find the inputs

Figures reload the AnnData and configuration. Keep inputs available at the recorded paths. New runs save a resolved config snapshot. For older runs whose snapshots contain relative paths, copy the original YAML and replace input paths with the correct absolute paths before plotting. Do not move data without updating references.

## No spots pass the threshold

This can reflect limited evidence or coarse Monte Carlo resolution. With B controls, the minimum empirical probability is `1/(B+1)`, before BH adjustment. The 99-control tutorial is deliberately small. Do not lower thresholds based on the observed result; report continuous effect summaries and prespecified sensitivity analyses.

## Can I pool donors or use the score as disease risk?

Analyze sections separately and treat donors as biological replicates. The score maps relative expression of genetically implicated genes within a section. It is not an individual genetic risk score and does not by itself test a disease-versus-control difference.

## Does a passing input check mean the analysis is valid?

No. It checks structure, overlap and common input problems. It does not validate the biological hypotheses, graph, covariate selection, matching quality or error rates. See [limitations](limitations.md).
