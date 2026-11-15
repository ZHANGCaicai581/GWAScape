from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import AttributionConfig
from .io_utils import SampleData, take_dense_columns
from .regions import RegionDefinition
from .trait_prior import TraitPriorResult


def attribute_genes_to_regions(
    sample: SampleData,
    prior: TraitPriorResult,
    region_summary: pd.DataFrame,
    regions: Dict[str, RegionDefinition],
    cfg: AttributionConfig,
    view_name: str,
) -> pd.DataFrame:
    if region_summary.empty:
        return pd.DataFrame()

    chosen = region_summary[region_summary["region_type"].isin(cfg.region_types)].copy()
    if chosen.empty:
        chosen = region_summary.copy()
    chosen = chosen.sort_values(["acat_p", "region_score"], ascending=[True, False]).head(
        int(cfg.top_regions_per_trait)
    )
    if chosen.empty:
        return pd.DataFrame()

    Xg = take_dense_columns(sample.X_log, prior.gene_indices)
    mu = Xg.mean(axis=0)
    sd = Xg.std(axis=0) + 1e-12
    denom_signed = np.sum(np.abs(prior.weights_signed)) + 1e-12
    denom_unsigned = np.sum(np.abs(prior.weights_unsigned)) + 1e-12

    rows: List[Dict[str, object]] = []
    for _, region_row in chosen.iterrows():
        region = regions.get(str(region_row["region_key"]))
        if region is None:
            continue
        mask = region.mask
        if int(mask.sum()) == 0:
            continue
        region_mean = Xg[mask].mean(axis=0)
        region_z = (region_mean - mu) / sd
        signed_contrib = (region_z * prior.weights_signed) / denom_signed
        unsigned_contrib = (region_z * prior.weights_unsigned) / denom_unsigned
        ranking_contrib = unsigned_contrib if view_name == "unsigned" else signed_contrib
        order = np.argsort(np.abs(ranking_contrib))[::-1][: int(cfg.top_genes_per_region)]
        for idx in order:
            rows.append(
                {
                    "trait": prior.trait_name,
                    "view": view_name,
                    "region_key": region.region_key,
                    "region_type": region.region_type,
                    "region_group": region.region_group,
                    "region_label": region.region_label,
                    "scale": region_row["scale"],
                    "gene": prior.used_genes[idx],
                    "trait_weight_signed": float(prior.weights_signed[idx]),
                    "trait_weight_unsigned": float(prior.weights_unsigned[idx]),
                    "region_gene_z": float(region_z[idx]),
                    "signed_contribution": float(signed_contrib[idx]),
                    "unsigned_contribution": float(unsigned_contrib[idx]),
                    "leave_one_out_delta": float(ranking_contrib[idx]),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        sort_col = "unsigned_contribution" if view_name == "unsigned" else "signed_contribution"
        df = df.sort_values(["trait", "region_key", sort_col], ascending=[True, True, False])
    return df
