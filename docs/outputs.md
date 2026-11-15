# Output reference

All paths below are relative to `<pipeline.output_dir>/<pipeline.sample_name>/`.

```text
config.original.yaml
config.snapshot.yaml
run_metadata.json
logs/pipeline.log
sample/sample_manifest.json
sample/gene_matching_stats.csv
sample/graph/
trait_manifest.csv
all_region_summary.csv
traits/<trait>/
  prior/
  unsigned/
    fields/
    regions/
    attribution/          # when enabled and nonempty
    topology/             # when enabled
    figures/              # after the figures command
cross_trait/              # when enabled and enough shared regions exist
```

## Adaptive spatial fields

`traits/<trait>/unsigned/fields/best_scale_per_spot.csv` has one row per observation. Always align tables by `barcode`, not by row position.

| Column | Meaning |
|---|---|
| `best_scale`, `best_scale_pos` | Scale maximizing the positive Z field; ties follow sorted scale order |
| `best_z`, `best_z_pos` | Positive-tail adaptive statistic: maximum Z across scales |
| `best_p`, `best_p_pos` | Plus-one empirical upper-tail probability against null maxima |
| `best_q`, `best_q_pos` | BH-adjusted positive-tail probability across observations |
| `hotspot_best` | 1 when positive Z and q meet the configured threshold and the positive tail is enabled |
| `best_scale_neg`, `best_z_neg` | Scale minimizing Z and that signed minimum Z |
| `best_p_neg`, `best_q_neg` | Lower-tail empirical probability and its separate BH adjustment |
| `depleted_best` | 1 when negative Z and lower-tail q meet the threshold and the negative tail is enabled |
| `best_status` | Enriched, depleted or nonsignificant; enriched takes display precedence if both flags are 1 |

The positive and negative families are corrected separately. These columns are not a joint two-sided test. `best_z` may be negative if all candidate scales have negative fields. A location-specific maximum is suitable for ranking and testing; use a single-scale field for a continuous spatial surface or topology.

`fields/scale_<m>.csv` contains the diffused observed score, null mean and stabilized standard deviation, `z_value`, positive and lower-tail probabilities and q values. These are scale-specific results, not the adaptive test. `summary_scales.csv` reports variance floors and field summaries.

## Regional results

`regions/region_summary.csv` contains both per-scale and cross-scale rows. For the native adaptive annotation test, select:

```python
regional = table.query("region_type == 'annotation' and scale_corrected == 1")
```

| Column | Meaning |
|---|---|
| `region_group`, `region_label` | Annotation column and label |
| `region_p_method` | `cross_scale_max_mean_z` for the adaptive annotation test |
| `scale_label` | `cross_scale` for adaptive rows; `scale_<m>` otherwise |
| `scale` | -1 is a cross-scale row marker, not a diffusion scale |
| `mean_z` | Regional mean at the selected positive-enrichment scale |
| `region_best_scale_pos`, `region_best_scale_neg` | Separately selected scales for each tail |
| `region_p_cross_scale_pos`, `region_p_cross_scale_neg` | Empirical regional tail probabilities |
| `region_q_cross_scale_pos`, `region_q_cross_scale_neg` | Separate BH adjustments over annotation regions within this trait, section and view |

For cross-scale rows, `acat_p` and `confirmatory_p` are historical aliases of the positive regional probability; **the test is not ACAT**. Scale-specific rows use ACAT to summarize spot probabilities and are descriptive when cross-scale correction is enabled.

The legacy label `region_inference_role="confirmatory"` indicates annotation-based selection, not a guarantee of calibrated inference. Annotations must actually be defined independently, and the [regional calibration limitation](limitations.md) still applies. Leave topology-derived basins exploratory.

## Attribution and visualization

`attribution/top_region_genes.csv` reports standardized regional expression and weighted gene contributions to the initial score. The bundled generic routine ranks candidate rows by regional probability and does not automatically restrict attribution to q-supported regions. It may report the same region at several scales; filter and deduplicate for a biological analysis.

`unsigned_contribution` is additive in the initial weighted standardized-expression score, before robust normalization and diffusion. `leave_one_out_delta` is a legacy alias of a contribution, **not** a refitted leave-one-gene-out pipeline. Attribution does not estimate causal effects or gene-level significance.

Plots are exploratory summaries. Visual "relevant" or "candidate" overlays are not additional confirmatory discoveries. Inspect the saved numerical tables when reporting results.

## Reproducibility files

`config.original.yaml` preserves the submitted YAML; `config.snapshot.yaml` resolves file paths for downstream plotting. `run_metadata.json` records dependency versions, the config hash, input paths and random seeds. It does not hash large input files or replace recording their accessions and checksums. Graph summaries record whether trait-gene exclusion actually occurred. Radius diagnostics use sampled, pruned transition distributions and are approximations.
