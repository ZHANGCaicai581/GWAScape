# Statistical method

GWAScape maps genetically implicated expression programs within each tissue section. Its inputs are gene-level evidence and spatial expression, not individual genotypes. The following describes the bundled default unsigned workflow; see the source and config snapshot for exact settings.

## 1. Select genes and construct the weighted expression score

Rank genes by unsigned association evidence, truncate to the configured top N, and intersect with the measured panel. Convert gene-level P values to weights `-log10(max(P, 1e-300))`, winsorize the retained weights, and standardize each gene across observations. Sum expression weighted by these weights and divide by the sum of their absolute values. Robustly standardize the resulting spatial score using its median and 1.4826 × MAD.

When prespecified, covariates are regressed from both observed and control scores, followed by robust restandardization. Scores are relative to their section. Positive and negative fields cannot be interpreted as signed genetic risk effects.

## 2. Construct the tissue graph

Build Gaussian-weighted nearest-neighbour graphs from coordinates, expression principal components and optional image features. Symmetrize edges, combine views by configured weights, and row-normalize to a transition matrix P. Optional self-loops retain local signal. Attempt to exclude trait genes before expression feature selection; record whether enough genes remained to do so.

The graph neighbours include the query point during neighbour search, then remove diagonal edges before optional self-loops. Thus a configured k does not promise exactly k nonself neighbours after symmetrization. Diffusion scales are graph steps, not physical-distance estimates.

## 3. Generate matched control gene sets

Default features include log mean expression, detection rate, variance, Moran's I on spatial and fused graphs, fused-graph Laplacian energy and absolute correlation to the trait program (up to 256 reference trait genes). Optional gene-level covariates can be included.

Robustly standardize matching features, find nearby eligible non-trait genes, and sample without replacement within each control set. When a local candidate pool is exhausted, sampling can fall back to the remaining non-trait pool. Each selected control inherits its corresponding trait gene's weight. Gene-set size, ordered weights and score transformations are shared between observation and controls.

## 4. Diffuse and repeat scale selection in the controls

For each candidate scale m, propagate the score as `f(m) = P^m t`. Compute a location-specific standardized field relative to the control distribution. A floor on the null standard deviation limits unstable division near zero variance.

The positive adaptive statistic is the maximum Z across scales. Each control undergoes the same maximization, using leave-one-control-out moments when enabled and enough controls exist. The stabilized floor for a scale is shared with the null calculation. The positive empirical probability is:

```text
p = (1 + number of control maxima >= observed maximum) / (B + 1)
```

The lower tail repeats this procedure for negative Z. BH adjustment is applied across observations separately within each trait, section, score view and tail. A positive hotspot additionally requires positive Z. Adaptive maxima support testing and ranking; continuous maps and topology use single-scale fields.

Repeating selection addresses the scale search, but matching does not make these exact randomization P values. It does not by itself establish nominal type-I-error or FDR control; see [known limitations](limitations.md).

## 5. Summarize prespecified regions

For each independent annotation region, average Z within the region at each scale, then maximize over scales. Repeat averaging and maximization for each control's standardized fields. Apply the same plus-one empirical tail calculation and BH correction across all eligible annotation regions within that trait, section, score view and tail.

Single-scale ACAT summaries are also exported for descriptive use. Regions selected from the observed field, including topological basins, remain exploratory. The historical `confirmatory` output label records annotation-based selection rather than proven calibration.

## 6. Interpret attribution and biological replication

Gene attribution decomposes the initial regional weighted-expression score before robust normalization and diffusion. It does not decompose the adaptive Z statistic and does not provide a gene-level significance test. The generic exporter does not automatically limit attribution to supported regions.

For cohort-level analyses, average repeated sections within donor before cross-donor comparisons. The CLI does not perform this aggregation automatically. Keep spatial map significance, regional matched-null tests and donor-level biological comparisons distinct.

## Related methods

MAGMA provides upstream gene-level association evidence: [de Leeuw et al., PLOS Computational Biology (2015)](https://doi.org/10.1371/journal.pcbi.1004219). gsMap is a distinct spatial GWAS framework: [Song et al., Nature (2025)](https://doi.org/10.1038/s41586-025-08757-x). GWAScape's method comparison depends on shared inputs and explicitly reported configurations; no universal superiority is implied by the workflow.
