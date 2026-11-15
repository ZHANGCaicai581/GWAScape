# Known limitations and evidence boundaries

## Regional calibration remains unresolved

In a development benchmark using **100 no-genetic-signal SNP GWAS draws on one fixed kidney section (HK2844_ST)**, GWAScape produced at least one regional BH discovery at nominal q ≤ 0.05 in **31/100 draws** (exact 95% interval 22.1–41.0%). The configured official gsMap pipeline did so in **3/100 draws** (0.6–8.5%). Because all regions were null in this experiment, these frequencies estimate both global-null FDR and family-wise error.

This result does not demonstrate nominal regional error control for GWAScape in that setting. Repeating scale selection in the controls addresses one source of selection bias but does not guarantee exchangeability of matched genes or calibration against a SNP-level null. The present packaging changes do not repair this issue. Treat regional significance cautiously and assess relevant null scenarios before confirmatory use.

The experiment used 1,057,263 shared SNPs, approximate blockwise EUR reference LD, fixed expression/graphs/labels, 10,000 GWAScape controls and scales 0, 1, 2, 4, 8 and 16. It was a zero-heritability experiment on one section, not a universal null assessment. The comparison used gsMap 1.73.7 with ±50-kb gene windows, native baseline and no-MHC regression weights, without enhancer links or an additional baseline. The methods test different native nulls. Neither fact removes the need to investigate the excess GWAScape discoveries.

These figures are transcribed from the completed development report `benchmark_design/gsmap_20261112/three_endpoint_benchmarks/results/benchmark_report.txt` in the research workspace. Full benchmark scripts, inputs and per-replicate results are not bundled in this core release; these numbers are a disclosed limitation, not a reproduced benchmark claim for this repository.

## What comparative performance currently supports

The same development study found higher mean glomerular ranking AP for GWAScape than configured gsMap in 14 kidney donors: 0.0789 versus 0.0586 at full depth and 0.0703 versus 0.0540 at 25% count retention. Paired donor intervals for the AP differences excluded zero. It did **not** establish a smaller reduction in AP from full depth. Higher ranking accuracy or self-map stability does not establish calibrated significance.

Other cohorts did not show uniform superiority, and these comparisons were not independent of method-development cohorts. Whole-pipeline comparisons also do not isolate the contribution of adaptive scale selection. Such a claim requires fixed-scale and unsmoothed ablations under the same design. No universal superiority or validated diagnostic performance is claimed here.

## Interpretation and scope

- **Unsigned evidence.** MAGMA gene-level evidence does not provide risk-increasing/protective direction. Positive and negative fields mean relative enrichment/depletion.
- **Matched controls.** Matching expression and spatial covariates is not exact randomization. Inspect overlap, control availability and null behavior; more replicates increase resolution but do not correct a misspecified null.
- **Graph dependence.** Graph choice changes the hypothesis and smoothing. Trait-gene exclusion may be skipped if too few genes remain; check the graph metadata and use a spatial-only sensitivity analysis.
- **Multiple testing.** Adjustment is within the configured family, not automatically across traits, sections, graph choices and both tails.
- **Targeted panels.** Restricted panels can have too few eligible controls. No imputation is performed. The manuscript's panel-restricted CosMx score is a separate analysis and is not the full pipeline implemented here.
- **Replication.** Locations within a section are dependent. Average repeated sections within donors before donor-level comparisons; this repository does not perform cohort-level aggregation automatically.
- **Attribution and topology.** Gene contributions are descriptive; discovered basins are data-dependent. Neither is proof of causal localization.
- **Scale and memory.** A graph step is not a physical distance. The general CLI materializes control arrays across scales; the presence of streaming utilities in the source does not make this CLI a streaming workflow.

The synthetic demo and regression tests establish software behavior. They do not establish clinical validity, universal type-I-error control or reproduction of every manuscript result.
