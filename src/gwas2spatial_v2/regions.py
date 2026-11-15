from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from gwas2spatial import bh_fdr

from .config import RegionConfig
from .field import TraitFieldResult
from .topology import TopologyResult


@dataclass
class RegionDefinition:
    region_key: str
    region_type: str
    region_group: str
    region_label: str
    scale: Optional[int]
    mask: np.ndarray
    peak_prominence: Optional[float] = None
    peak_signal: Optional[float] = None


def build_regions(
    barcodes: np.ndarray,
    obs: pd.DataFrame,
    topology: Optional[TopologyResult],
    cfg: RegionConfig,
) -> Tuple[Dict[str, RegionDefinition], pd.DataFrame]:
    regions: Dict[str, RegionDefinition] = {}
    membership_rows: List[Dict[str, object]] = []

    for column in cfg.annotation_columns:
        if column not in obs.columns:
            continue
        values = obs[column].astype(str).fillna("NA")
        for label in sorted(values.unique()):
            mask = values.to_numpy() == label
            if int(mask.sum()) < cfg.min_region_size:
                continue
            key = f"annotation::{column}::{label}"
            regions[key] = RegionDefinition(
                region_key=key,
                region_type="annotation",
                region_group=column,
                region_label=label,
                scale=None,
                mask=np.asarray(mask, dtype=bool),
                peak_prominence=None,
                peak_signal=None,
            )
            if cfg.save_spot_memberships:
                membership_rows.extend(
                    {
                        "region_key": key,
                        "barcode": str(barcode),
                    }
                    for barcode in barcodes[mask]
                )

    if topology is not None:
        for scale, assignments in topology.assignments_by_scale.items():
            for basin_id in np.unique(assignments):
                mask = assignments == basin_id
                if int(mask.sum()) < cfg.min_region_size:
                    continue
                key = f"basin::scale_{int(scale)}::basin_{int(basin_id)}"
                regions[key] = RegionDefinition(
                    region_key=key,
                    region_type="basin",
                    region_group=f"scale_{int(scale)}",
                    region_label=f"basin_{int(basin_id)}",
                    scale=int(scale),
                    mask=np.asarray(mask, dtype=bool),
                    peak_prominence=(
                        topology.peak_prominence_by_scale.get(int(scale), {}).get(int(basin_id))
                    ),
                    peak_signal=(
                        topology.peak_signal_by_scale.get(int(scale), {}).get(int(basin_id))
                    ),
                )
                if cfg.save_spot_memberships:
                    membership_rows.extend(
                        {
                            "region_key": key,
                            "barcode": str(barcode),
                        }
                        for barcode in barcodes[mask]
                    )

    membership_df = pd.DataFrame(membership_rows)
    return regions, membership_df


def summarize_regions(
    trait_name: str,
    view_name: str,
    field_result: TraitFieldResult,
    regions: Dict[str, RegionDefinition],
    cfg: RegionConfig | None = None,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    scales = sorted(field_result.scale_results)
    for region in regions.values():
        region_scales = [region.scale] if region.region_type == "basin" and region.scale is not None else scales
        for scale in region_scales:
            res = field_result.scale_results[int(scale)]
            mask = region.mask
            if int(mask.sum()) == 0:
                continue
            field_vals = res.observed[mask]
            z_vals = res.z_value[mask]
            q_vals = res.q_value[mask]
            p_vals = res.p_value[mask]
            q_lower_vals = res.q_value_lower[mask]
            p_lower_vals = res.p_value_lower[mask]
            hotspot = res.hotspot[mask]
            coldspot = res.coldspot[mask]
            acat_p = _cauchy_combine(p_vals)
            acat_p_lower = _cauchy_combine(p_lower_vals)
            mean_z = float(z_vals.mean())
            score_sign = 1.0 if mean_z >= 0 else -1.0
            region_score = float(-np.log10(max(acat_p, 1e-300)))
            signed_region_score = float(score_sign * region_score)
            depletion_score = float(-np.log10(max(acat_p_lower, 1e-300)))
            role = _region_inference_role(region, cfg)
            if (
                cfg is not None
                and cfg.cross_scale_region_correction
                and region.region_type == "annotation"
            ):
                role = "scale_specific_descriptive"
            confirmatory_p = float(acat_p) if role == "confirmatory" else np.nan
            topology_peak_signal = (
                float(region.peak_signal)
                if region.peak_signal is not None and np.isfinite(region.peak_signal)
                else float(z_vals.max())
            )
            rows.append(
                {
                    "trait": trait_name,
                    "view": view_name,
                    "scale": int(scale),
                    "scale_label": f"scale_{int(scale)}",
                    "scale_corrected": 0,
                    "region_type": region.region_type,
                    "region_group": region.region_group,
                    "region_label": region.region_label,
                    "region_key": region.region_key,
                    "topology_peak_prominence": region.peak_prominence,
                    "topology_peak_signal": topology_peak_signal,
                    "basin_signal_range": float(z_vals.max() - z_vals.min()),
                    "n_spots": int(mask.sum()),
                    "mean_field": float(field_vals.mean()),
                    "mean_z": mean_z,
                    "max_z": float(z_vals.max()),
                    "min_z": float(z_vals.min()),
                    "hotspot_frac": float(hotspot.mean()),
                    "coldspot_frac": float(coldspot.mean()),
                    "min_q": float(q_vals.min()),
                    "min_q_lower": float(q_lower_vals.min()),
                    "acat_p": float(acat_p),
                    "acat_p_lower": float(acat_p_lower),
                    "region_p_method": "acat_spot_p",
                    "region_score": region_score,
                    "signed_region_score": signed_region_score,
                    "depletion_score": depletion_score,
                    "region_best_scale_pos": np.nan,
                    "region_best_scale_neg": np.nan,
                    "region_p_cross_scale_pos": np.nan,
                    "region_p_cross_scale_neg": np.nan,
                    "region_q_cross_scale_pos": np.nan,
                    "region_q_cross_scale_neg": np.nan,
                    "region_inference_role": role,
                    "selection_independent": int(region.region_type == "annotation"),
                    "confirmatory_p": confirmatory_p,
                    "confirmatory_region_score": region_score if role == "confirmatory" else np.nan,
                    "confirmatory_q": np.nan,
                }
            )
        if cfg is not None and cfg.cross_scale_region_correction and region.region_type == "annotation":
            cross_row = _cross_scale_region_row(
                trait_name=trait_name,
                view_name=view_name,
                field_result=field_result,
                region=region,
            )
            if cross_row is not None:
                rows.append(cross_row)
    df = pd.DataFrame(rows)
    if not df.empty:
        _add_cross_scale_region_q_values(df)
        df = df.sort_values(["acat_p", "region_type", "scale", "region_key"]).reset_index(drop=True)
    return df


def _cross_scale_region_row(
    *,
    trait_name: str,
    view_name: str,
    field_result: TraitFieldResult,
    region: RegionDefinition,
) -> Dict[str, object] | None:
    scales = sorted(field_result.scale_results)
    if not scales or not field_result.null_z_by_scale:
        return None
    mask = region.mask
    if int(mask.sum()) == 0:
        return None
    first_null = field_result.null_z_by_scale.get(scales[0])
    if first_null is None or first_null.shape[0] == 0:
        return None

    mean_z_by_scale = np.array(
        [field_result.scale_results[int(scale)].z_value[mask].mean() for scale in scales],
        dtype=float,
    )
    best_idx_pos = int(np.argmax(mean_z_by_scale))
    best_idx_neg = int(np.argmax(-mean_z_by_scale))
    best_scale_pos = int(scales[best_idx_pos])
    best_scale_neg = int(scales[best_idx_neg])
    obs_pos = float(mean_z_by_scale[best_idx_pos])
    obs_neg = float(-mean_z_by_scale[best_idx_neg])

    null_max_pos = None
    null_max_neg = None
    for scale in scales:
        null_z = field_result.null_z_by_scale.get(int(scale))
        if null_z is None or null_z.shape[0] == 0:
            return None
        null_region = np.asarray(null_z[:, mask].mean(axis=1), dtype=float)
        null_max_pos = null_region if null_max_pos is None else np.maximum(null_max_pos, null_region)
        null_region_neg = -null_region
        null_max_neg = (
            null_region_neg
            if null_max_neg is None
            else np.maximum(null_max_neg, null_region_neg)
        )
    assert null_max_pos is not None
    assert null_max_neg is not None
    n_null = float(null_max_pos.shape[0])
    p_pos = float((1.0 + np.sum(null_max_pos >= obs_pos)) / (n_null + 1.0))
    p_neg = float((1.0 + np.sum(null_max_neg >= obs_neg)) / (n_null + 1.0))

    res = field_result.scale_results[best_scale_pos]
    field_vals = res.observed[mask]
    z_vals = res.z_value[mask]
    q_vals = res.q_value[mask]
    p_vals = res.p_value[mask]
    q_lower_vals = res.q_value_lower[mask]
    p_lower_vals = res.p_value_lower[mask]
    hotspot = res.hotspot[mask]
    coldspot = res.coldspot[mask]
    region_score = float(-np.log10(max(p_pos, 1e-300)))
    signed_region_score = float((1.0 if obs_pos >= 0 else -1.0) * region_score)
    depletion_score = float(-np.log10(max(p_neg, 1e-300)))
    return {
        "trait": trait_name,
        "view": view_name,
        "scale": -1,
        "scale_label": "cross_scale",
        "scale_corrected": 1,
        "region_type": region.region_type,
        "region_group": region.region_group,
        "region_label": region.region_label,
        "region_key": f"{region.region_key}::cross_scale",
        "topology_peak_prominence": np.nan,
        "topology_peak_signal": float(z_vals.max()),
        "basin_signal_range": float(z_vals.max() - z_vals.min()),
        "n_spots": int(mask.sum()),
        "mean_field": float(field_vals.mean()),
        "mean_z": obs_pos,
        "max_z": float(z_vals.max()),
        "min_z": float(z_vals.min()),
        "hotspot_frac": float(hotspot.mean()),
        "coldspot_frac": float(coldspot.mean()),
        "min_q": float(q_vals.min()),
        "min_q_lower": float(q_lower_vals.min()),
        "acat_p": p_pos,
        "acat_p_lower": p_neg,
        "region_p_method": "cross_scale_max_mean_z",
        "region_score": region_score,
        "signed_region_score": signed_region_score,
        "depletion_score": depletion_score,
        "region_best_scale_pos": best_scale_pos,
        "region_best_scale_neg": best_scale_neg,
        "region_p_cross_scale_pos": p_pos,
        "region_p_cross_scale_neg": p_neg,
        "region_q_cross_scale_pos": np.nan,
        "region_q_cross_scale_neg": np.nan,
        "region_inference_role": "confirmatory",
        "selection_independent": 1,
        "confirmatory_p": p_pos,
        "confirmatory_region_score": region_score,
        "confirmatory_q": np.nan,
    }


def _add_cross_scale_region_q_values(df: pd.DataFrame) -> None:
    cross = df["region_p_method"].astype(str).eq("cross_scale_max_mean_z")
    if not cross.any():
        return
    pos = pd.to_numeric(df.loc[cross, "region_p_cross_scale_pos"], errors="coerce").to_numpy(dtype=float)
    neg = pd.to_numeric(df.loc[cross, "region_p_cross_scale_neg"], errors="coerce").to_numpy(dtype=float)
    df.loc[cross, "region_q_cross_scale_pos"] = bh_fdr(pos)
    df.loc[cross, "region_q_cross_scale_neg"] = bh_fdr(neg)
    df.loc[cross, "confirmatory_q"] = df.loc[cross, "region_q_cross_scale_pos"].to_numpy(dtype=float)


def _region_inference_role(region: RegionDefinition, cfg: RegionConfig | None) -> str:
    if region.region_type == "annotation":
        return "confirmatory"
    mode = "exploratory" if cfg is None else cfg.basin_inference_mode
    return "confirmatory" if mode == "confirmatory" else "exploratory"


def _cauchy_combine(p_values: np.ndarray) -> float:
    p = np.clip(np.asarray(p_values, dtype=float), 1e-15, 1.0 - 1e-15)
    t_stat = np.mean(np.tan((0.5 - p) * np.pi))
    p_comb = 0.5 - np.arctan(t_stat) / np.pi
    return float(np.clip(p_comb, 0.0, 1.0))
