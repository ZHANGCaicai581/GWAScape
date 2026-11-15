from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gwas2spatial import bh_fdr, diffuse_signal

from .config import FieldConfig


@dataclass
class ScaleFieldResult:
    scale: int
    observed: np.ndarray
    null_mean: np.ndarray
    null_std: np.ndarray
    null_std_floor: float
    low_variance_spots: int
    p_value: np.ndarray
    q_value: np.ndarray
    p_value_lower: np.ndarray
    q_value_lower: np.ndarray
    z_value: np.ndarray
    hotspot: np.ndarray
    coldspot: np.ndarray


@dataclass
class TraitFieldResult:
    field_name: str
    scale_results: Dict[int, ScaleFieldResult]
    summary_table: pd.DataFrame
    best_scale_table: pd.DataFrame
    null_z_by_scale: Dict[int, np.ndarray]


def infer_multiscale_fields(
    observed_score: np.ndarray,
    control_scores: np.ndarray,
    random_walk: sp.csr_matrix,
    scales: List[int],
    cfg: FieldConfig,
) -> TraitFieldResult:
    scale_results: Dict[int, ScaleFieldResult] = {}
    summary_rows = []
    observed_fields = {m: _diffuse_vector(random_walk, observed_score, m) for m in scales}
    null_fields = {m: _diffuse_controls(random_walk, control_scores, m) for m in scales}
    null_z_by_scale: Dict[int, np.ndarray] = {}

    for m in scales:
        res = _summarize_scale(scale=m, observed=observed_fields[m], null=null_fields[m], cfg=cfg)
        null_z_by_scale[m] = _standardize_null_replicates(
            null_fields[m],
            res.null_mean,
            res.null_std,
            res.null_std_floor,
            use_loo=cfg.loo_null_standardization,
        )
        scale_results[m] = res
        summary_rows.append(
            {
                "scale": m,
                "mean_observed": float(res.observed.mean()),
                "max_observed": float(res.observed.max()),
                "null_std_floor": float(res.null_std_floor),
                "low_variance_spots": int(res.low_variance_spots),
                "low_variance_frac": float(res.low_variance_spots / max(1, len(res.observed))),
                "mean_z": float(res.z_value.mean()),
                "max_z": float(res.z_value.max()),
                "hotspot_frac": float(res.hotspot.mean()),
                "coldspot_frac": float(res.coldspot.mean()),
                "min_q": float(res.q_value.min()),
                "min_q_lower": float(res.q_value_lower.min()),
            }
        )

    best_scale = _best_scale_table(scale_results, null_z_by_scale, cfg)
    return TraitFieldResult(
        field_name="trait_field",
        scale_results=scale_results,
        summary_table=pd.DataFrame(summary_rows),
        best_scale_table=best_scale,
        null_z_by_scale=null_z_by_scale,
    )


def _diffuse_vector(random_walk: sp.csr_matrix, values: np.ndarray, scale: int) -> np.ndarray:
    out = np.asarray(values, dtype=float).ravel()
    if int(scale) <= 0:
        return out
    return np.asarray(diffuse_signal(random_walk, out, int(scale)), dtype=float).ravel()


def _diffuse_controls(random_walk: sp.csr_matrix, controls: np.ndarray, scale: int) -> np.ndarray:
    if controls.shape[0] == 0:
        return np.zeros((0, random_walk.shape[0]), dtype=float)
    if int(scale) <= 0:
        return np.asarray(controls, dtype=float)
    out = np.zeros_like(controls, dtype=float)
    for i in range(controls.shape[0]):
        out[i] = _diffuse_vector(random_walk, controls[i], int(scale))
    return out


def _summarize_scale(
    scale: int,
    observed: np.ndarray,
    null: np.ndarray,
    cfg: FieldConfig,
) -> ScaleFieldResult:
    if null.shape[0] == 0:
        null_mean = np.zeros_like(observed)
        null_std = np.ones_like(observed)
        null_std_floor = 1.0
        low_variance_spots = 0
        z = observed.copy()
        p = np.ones_like(observed)
        q = np.ones_like(observed)
        p_lower = np.ones_like(observed)
        q_lower = np.ones_like(observed)
    else:
        null_mean = null.mean(axis=0)
        null_std_raw = np.asarray(null.std(axis=0), dtype=float)
        null_std, null_std_floor, low_variance_spots = _stabilize_null_std(null_std_raw)
        z = (observed - null_mean) / null_std
        p = (1.0 + np.sum(null >= observed[None, :], axis=0)) / (null.shape[0] + 1.0)
        q = bh_fdr(p)
        p_lower = (1.0 + np.sum(null <= observed[None, :], axis=0)) / (null.shape[0] + 1.0)
        q_lower = bh_fdr(p_lower)
    allow_positive = cfg.test_directions in {"positive", "both"}
    allow_negative = cfg.test_directions in {"negative", "both"}
    hotspot = ((q <= cfg.fdr) & (z > 0) & allow_positive).astype(int)
    coldspot = ((q_lower <= cfg.fdr) & (z < 0) & allow_negative).astype(int)
    return ScaleFieldResult(
        scale=int(scale),
        observed=observed,
        null_mean=np.asarray(null_mean, dtype=float),
        null_std=np.asarray(null_std, dtype=float),
        null_std_floor=float(null_std_floor),
        low_variance_spots=int(low_variance_spots),
        p_value=np.asarray(p, dtype=float),
        q_value=np.asarray(q, dtype=float),
        p_value_lower=np.asarray(p_lower, dtype=float),
        q_value_lower=np.asarray(q_lower, dtype=float),
        z_value=np.asarray(z, dtype=float),
        hotspot=np.asarray(hotspot, dtype=int),
        coldspot=np.asarray(coldspot, dtype=int),
    )


def _stabilize_null_std(null_std_raw: np.ndarray) -> tuple[np.ndarray, float, int]:
    positive = np.asarray(null_std_raw[np.isfinite(null_std_raw) & (null_std_raw > 0)], dtype=float)
    if positive.size == 0:
        floor = 1e-6
    else:
        floor = max(float(np.quantile(positive, 0.01)), 1e-6)
    low_variance = np.asarray(null_std_raw < floor, dtype=bool)
    stabilized = np.maximum(np.asarray(null_std_raw, dtype=float), floor)
    return stabilized, float(floor), int(low_variance.sum())


def _best_scale_table(
    scale_results: Dict[int, ScaleFieldResult],
    null_z_by_scale: Dict[int, np.ndarray],
    cfg: FieldConfig,
) -> pd.DataFrame:
    scales = sorted(scale_results)
    n = len(next(iter(scale_results.values())).observed)
    z_mat = np.vstack([scale_results[m].z_value for m in scales])
    best_idx_pos = np.argmax(z_mat, axis=0)
    best_scale_pos = np.array([scales[i] for i in best_idx_pos], dtype=int)
    best_z_pos = z_mat[best_idx_pos, np.arange(n)]
    best_idx_neg = np.argmin(z_mat, axis=0)
    best_scale_neg = np.array([scales[i] for i in best_idx_neg], dtype=int)
    best_z_neg = z_mat[best_idx_neg, np.arange(n)]
    best_neg_stat = -best_z_neg
    n_null = next(iter(null_z_by_scale.values())).shape[0] if null_z_by_scale else 0
    if n_null > 0:
        null_max_pos = None
        null_max_neg = None
        for scale in scales:
            null_z = null_z_by_scale[scale]
            null_max_pos = null_z if null_max_pos is None else np.maximum(null_max_pos, null_z)
            null_neg = -null_z
            null_max_neg = null_neg if null_max_neg is None else np.maximum(null_max_neg, null_neg)
        assert null_max_pos is not None
        assert null_max_neg is not None
        best_p_pos = (1.0 + np.sum(null_max_pos >= best_z_pos[None, :], axis=0)) / (float(n_null) + 1.0)
        best_p_neg = (1.0 + np.sum(null_max_neg >= best_neg_stat[None, :], axis=0)) / (float(n_null) + 1.0)
    else:
        best_p_pos = np.ones(n, dtype=float)
        best_p_neg = np.ones(n, dtype=float)
    best_q_pos = bh_fdr(best_p_pos)
    best_q_neg = bh_fdr(best_p_neg)
    allow_positive = cfg.test_directions in {"positive", "both"}
    allow_negative = cfg.test_directions in {"negative", "both"}
    hotspot_best = ((best_q_pos <= float(cfg.fdr)) & (best_z_pos > 0) & allow_positive).astype(int)
    depleted_best = ((best_q_neg <= float(cfg.fdr)) & (best_z_neg < 0) & allow_negative).astype(int)
    status = np.full(n, "nonsignificant", dtype=object)
    status[depleted_best.astype(bool)] = "depleted"
    status[hotspot_best.astype(bool)] = "enriched"
    return pd.DataFrame(
        {
            "best_scale": best_scale_pos,
            "best_z": best_z_pos,
            "best_p": best_p_pos,
            "best_q": best_q_pos,
            "hotspot_best": hotspot_best,
            "best_scale_pos": best_scale_pos,
            "best_z_pos": best_z_pos,
            "best_p_pos": best_p_pos,
            "best_q_pos": best_q_pos,
            "best_scale_neg": best_scale_neg,
            "best_z_neg": best_z_neg,
            "best_p_neg": best_p_neg,
            "best_q_neg": best_q_neg,
            "depleted_best": depleted_best,
            "best_status": status,
        }
    )


def _standardize_null_replicates(
    null: np.ndarray,
    null_mean: np.ndarray,
    null_std: np.ndarray,
    null_std_floor: float,
    use_loo: bool,
) -> np.ndarray:
    null = np.asarray(null, dtype=float)
    if null.shape[0] < 3 or not use_loo:
        return (null - null_mean[None, :]) / null_std[None, :]
    b = float(null.shape[0])
    sum_null = null.sum(axis=0, keepdims=True)
    sum_sq_null = np.square(null).sum(axis=0, keepdims=True)
    loo_n = b - 1.0
    loo_mean = (sum_null - null) / loo_n
    loo_second = (sum_sq_null - np.square(null)) / loo_n
    loo_var = np.maximum(loo_second - np.square(loo_mean), 0.0)
    loo_std = np.maximum(np.sqrt(loo_var), float(null_std_floor))
    return (null - loo_mean) / loo_std
