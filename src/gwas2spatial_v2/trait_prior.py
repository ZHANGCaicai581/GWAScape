from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from numba import njit
from sklearn.neighbors import NearestNeighbors

from gwas2spatial import robust_zscore, winsorize

from .config import FieldConfig, NullModelConfig, TraitSpec
from .io_utils import SampleData, take_dense_columns


TRAIT_CORRELATION_REFERENCE_CAP = 256


@dataclass
class TraitPriorResult:
    trait_name: str
    used_genes: List[str]
    weights_signed: np.ndarray
    weights_unsigned: np.ndarray
    gene_indices: np.ndarray
    signed_score: np.ndarray
    unsigned_score: np.ndarray
    control_signed: np.ndarray
    control_unsigned: np.ndarray
    control_gene_sets: np.ndarray
    control_match_on: List[str]
    trait_table: pd.DataFrame


def build_trait_prior(
    trait: TraitSpec,
    sample: SampleData,
    gene_stats: pd.DataFrame,
    field_cfg: FieldConfig,
    null_cfg: NullModelConfig,
    *,
    materialize_control_scores: bool = True,
) -> TraitPriorResult:
    trait_table = pd.read_csv(trait.magma_csv)
    if trait.gene_col not in trait_table.columns:
        raise KeyError(f"Trait {trait.name!r} missing gene column {trait.gene_col!r}.")
    if trait.score_col not in trait_table.columns:
        raise KeyError(f"Trait {trait.name!r} missing score column {trait.score_col!r}.")

    genes = trait_table[trait.gene_col].astype(str).str.upper()
    raw_scores = pd.to_numeric(trait_table[trait.score_col], errors="coerce").to_numpy()
    mask = np.isfinite(raw_scores)
    trait_table = trait_table.loc[mask].copy()
    trait_table["_gene_upper"] = genes.loc[mask].to_numpy()
    trait_table["_weight_raw"] = raw_scores[mask]

    p_col = _resolve_p_column(trait_table, trait)
    if p_col is not None:
        trait_table["_p_value"] = pd.to_numeric(trait_table[p_col], errors="coerce").to_numpy()
    else:
        trait_table["_p_value"] = np.nan
    trait_table["_weight_unsigned"] = _derive_unsigned_weights(
        raw_scores=trait_table["_weight_raw"].to_numpy(dtype=float),
        p_values=trait_table["_p_value"].to_numpy(dtype=float),
        mode=trait.unsigned_weight_mode,
    )
    trait_table = (
        trait_table.sort_values("_weight_unsigned", ascending=False)
        .drop_duplicates("_gene_upper")
    )
    if trait.top_n is not None:
        trait_table = trait_table.iloc[: trait.top_n].copy()
    if trait_table.empty:
        raise ValueError(f"Trait {trait.name!r} has no usable MAGMA rows after filtering.")

    gene_to_idx = {}
    for idx, gene in enumerate(sample.gene_names.astype(str)):
        gene_upper = gene.upper()
        if gene_upper not in gene_to_idx:
            gene_to_idx[gene_upper] = idx
    used_rows = trait_table[trait_table["_gene_upper"].isin(gene_to_idx)].copy()
    if len(used_rows) < trait.min_overlap:
        raise ValueError(
            f"Trait {trait.name!r} overlaps only {len(used_rows)} genes with the ST data; "
            f"need at least {trait.min_overlap}."
        )

    gene_indices = np.array([gene_to_idx[g] for g in used_rows["_gene_upper"]], dtype=int)
    used_genes = used_rows["_gene_upper"].tolist()
    signed_weights = winsorize(
        used_rows["_weight_raw"].to_numpy(dtype=float),
        field_cfg.winsor_q_low,
        field_cfg.winsor_q_high,
    )
    unsigned_weights = winsorize(
        used_rows["_weight_unsigned"].to_numpy(dtype=float),
        field_cfg.winsor_q_low,
        field_cfg.winsor_q_high,
    )

    Xg = take_dense_columns(sample.X_log, gene_indices)
    if field_cfg.zscore_genes and Xg.shape[1] > 0:
        mu = Xg.mean(axis=0, keepdims=True)
        sd = Xg.std(axis=0, keepdims=True) + 1e-12
        Xg = (Xg - mu) / sd

    n_spots = int(sample.X_log.shape[0])
    n_null = int(null_cfg.n_samples)
    if field_cfg.use_signed_scores:
        signed_score = _weighted_score(Xg, signed_weights, positive_clip=field_cfg.positive_clip)
    else:
        signed_score = np.zeros(n_spots, dtype=float)
    if field_cfg.use_unsigned_scores:
        unsigned_score = _weighted_score(Xg, unsigned_weights, positive_clip=field_cfg.positive_clip)
    else:
        unsigned_score = np.zeros(n_spots, dtype=float)

    gene_stats_for_matching = gene_stats.copy()
    match_on = list(null_cfg.match_on)
    if null_cfg.match_trait_correlation:
        gene_stats_for_matching["trait_mean_abs_corr"] = _mean_abs_corr_to_trait_genes(
            sample.X_log,
            gene_indices,
        )
        if "trait_mean_abs_corr" not in match_on:
            match_on.append("trait_mean_abs_corr")

    control_gene_sets = _sample_control_gene_sets(
        gene_stats=gene_stats_for_matching,
        gene_indices=gene_indices,
        n_samples=null_cfg.n_samples,
        seed=null_cfg.seed,
        min_controls_per_set=null_cfg.min_controls_per_set,
        match_on=match_on,
        feature_match_k=null_cfg.feature_match_k,
    )
    control_signed = (
        _control_score_matrix(
            X_log=sample.X_log,
            control_gene_sets=control_gene_sets,
            weights=signed_weights,
            positive_clip=field_cfg.positive_clip,
            zscore_genes=field_cfg.zscore_genes,
        )
        if field_cfg.use_signed_scores and materialize_control_scores
        else np.zeros((n_null if materialize_control_scores else 0, n_spots), dtype=float)
    )
    control_unsigned = (
        _control_score_matrix(
            X_log=sample.X_log,
            control_gene_sets=control_gene_sets,
            weights=unsigned_weights,
            positive_clip=field_cfg.positive_clip,
            zscore_genes=field_cfg.zscore_genes,
        )
        if field_cfg.use_unsigned_scores and materialize_control_scores
        else np.zeros((n_null if materialize_control_scores else 0, n_spots), dtype=float)
    )
    if field_cfg.score_adjustment_covariates:
        if field_cfg.use_signed_scores:
            signed_score, control_signed = _adjust_observed_and_controls(
                signed_score,
                control_signed,
                sample.adata.obs,
                field_cfg.score_adjustment_covariates,
            )
        if field_cfg.use_unsigned_scores:
            unsigned_score, control_unsigned = _adjust_observed_and_controls(
                unsigned_score,
                control_unsigned,
                sample.adata.obs,
                field_cfg.score_adjustment_covariates,
            )

    used_rows = used_rows.rename(
        columns={trait.gene_col: "gene_original", trait.score_col: "trait_score_raw"}
    )
    used_rows["gene"] = used_genes
    used_rows["trait_p_value"] = used_rows["_p_value"].to_numpy(dtype=float)
    used_rows["trait_weight_signed"] = signed_weights
    used_rows["trait_weight_unsigned"] = unsigned_weights
    used_rows["trait_unsigned_weight_mode"] = trait.unsigned_weight_mode

    return TraitPriorResult(
        trait_name=trait.name,
        used_genes=used_genes,
        weights_signed=signed_weights,
        weights_unsigned=unsigned_weights,
        gene_indices=gene_indices,
        signed_score=signed_score,
        unsigned_score=unsigned_score,
        control_signed=control_signed,
        control_unsigned=control_unsigned,
        control_gene_sets=control_gene_sets,
        control_match_on=match_on,
        trait_table=used_rows,
    )


def _weighted_score(Xg: np.ndarray, weights: np.ndarray, positive_clip: bool) -> np.ndarray:
    denom = np.sum(np.abs(weights)) + 1e-12
    score = np.asarray((Xg @ weights) / denom, dtype=float).ravel()
    score = robust_zscore(score)
    if positive_clip:
        score = np.maximum(score, 0.0)
    return np.asarray(score, dtype=float)


def _adjust_observed_and_controls(
    observed_score: np.ndarray,
    control_scores: np.ndarray,
    obs: pd.DataFrame,
    covariates: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    design = _build_score_adjustment_design(obs, covariates)
    if design is None:
        return observed_score, control_scores
    observed_adj = _residualize_score_matrix(observed_score[None, :], design)[0]
    if control_scores.shape[0] == 0:
        return observed_adj, control_scores
    control_adj = _residualize_score_matrix(control_scores, design)
    return observed_adj, control_adj


def _build_score_adjustment_design(obs: pd.DataFrame, covariates: List[str]) -> np.ndarray | None:
    frames = []
    for col in covariates:
        if col not in obs.columns:
            continue
        series = obs[col]
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() >= max(3, int(0.2 * len(series))):
            fill = float(np.nanmedian(numeric.to_numpy(dtype=float)))
            frames.append(
                pd.DataFrame(
                    {col: numeric.fillna(fill).to_numpy(dtype=float)},
                    index=obs.index,
                )
            )
        else:
            categorical = series.astype("category")
            dummies = pd.get_dummies(categorical, prefix=col, dummy_na=True, drop_first=True)
            if dummies.shape[1] > 0:
                frames.append(dummies.astype(float))
    if not frames:
        return None
    cov = pd.concat(frames, axis=1).to_numpy(dtype=float)
    cov = np.asarray(cov, dtype=float)
    med = np.nanmedian(cov, axis=0)
    cov = np.where(np.isfinite(cov), cov, med[None, :])
    sd = np.nanstd(cov, axis=0)
    keep = sd > 1e-10
    if not np.any(keep):
        return None
    cov = (cov[:, keep] - np.nanmean(cov[:, keep], axis=0)) / (sd[keep] + 1e-12)
    return np.column_stack([np.ones(cov.shape[0], dtype=float), cov])


def _residualize_score_matrix(scores: np.ndarray, design: np.ndarray) -> np.ndarray:
    y = np.asarray(scores, dtype=float)
    beta = np.linalg.pinv(design) @ y.T
    resid = y.T - design @ beta
    resid = resid.T
    out = np.zeros_like(resid, dtype=float)
    for i in range(resid.shape[0]):
        out[i] = robust_zscore(resid[i])
    return out


def _sample_control_gene_sets(
    gene_stats: pd.DataFrame,
    gene_indices: np.ndarray,
    n_samples: int,
    seed: int,
    min_controls_per_set: int,
    match_on: List[str],
    feature_match_k: int,
) -> np.ndarray:
    if n_samples <= 0:
        return np.zeros((0, len(gene_indices)), dtype=int)

    g = len(gene_stats)
    non_gwas = np.setdiff1d(np.arange(g, dtype=int), gene_indices)
    if non_gwas.size < max(min_controls_per_set, len(gene_indices)):
        raise ValueError("Too few non-GWAS genes to construct matched controls.")

    match_cols = [col for col in match_on if col in gene_stats.columns]
    if not match_cols:
        raise ValueError("No requested null-model matching columns were found in gene statistics.")

    features = gene_stats[match_cols].copy()
    for col in match_cols:
        vec = pd.to_numeric(features[col], errors="coerce")
        fill = float(np.nanmedian(vec.to_numpy(dtype=float)))
        features[col] = vec.fillna(fill)
    X = features.to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0) * 1.4826
    mad = np.where(mad < 1e-8, 1.0, mad)
    Xz = (X - med) / mad

    candidate = Xz[non_gwas]
    k = max(1, min(int(feature_match_k), candidate.shape[0]))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(candidate)
    _, idx = nn.kneighbors(Xz[gene_indices])
    neighbor_pools = non_gwas[idx]

    # Sequential sampling keeps every replicate unique. Compiling this loop is
    # essential for whole-transcriptome priors with thousands of matched genes.
    return _sample_unique_controls_numba(
        np.ascontiguousarray(neighbor_pools, dtype=np.int32),
        np.ascontiguousarray(non_gwas, dtype=np.int32),
        int(n_samples),
        int(seed),
        int(g),
    )


@njit(cache=True)
def _sample_unique_controls_numba(
    neighbor_pools: np.ndarray,
    non_gwas: np.ndarray,
    n_samples: int,
    seed: int,
    n_genes: int,
) -> np.ndarray:
    """Sample matched controls without replacement using deterministic RNG."""
    np.random.seed(seed)
    n_trait, k = neighbor_pools.shape
    result = np.empty((n_samples, n_trait), dtype=np.int32)
    used = np.zeros(n_genes, dtype=np.uint8)
    for replicate in range(n_samples):
        used[:] = 0
        for position in range(n_trait):
            pick = -1
            # Fast path when the local feature-matched pool is not saturated.
            for _ in range(16):
                candidate = neighbor_pools[position, np.random.randint(0, k)]
                if used[candidate] == 0:
                    pick = candidate
                    break
            if pick < 0:
                available_count = 0
                for column in range(k):
                    candidate = neighbor_pools[position, column]
                    if used[candidate] == 0:
                        available_count += 1
                if available_count > 0:
                    target = np.random.randint(0, available_count)
                    seen = 0
                    for column in range(k):
                        candidate = neighbor_pools[position, column]
                        if used[candidate] == 0:
                            if seen == target:
                                pick = candidate
                                break
                            seen += 1
            if pick < 0:
                # At most n_trait genes are used from a larger candidate pool,
                # so rejection sampling remains efficient in this fallback.
                while True:
                    candidate = non_gwas[np.random.randint(0, non_gwas.size)]
                    if used[candidate] == 0:
                        pick = candidate
                        break
            result[replicate, position] = pick
            used[pick] = 1
    return result


def _control_score_matrix(
    X_log,
    control_gene_sets: np.ndarray,
    weights: np.ndarray,
    positive_clip: bool,
    zscore_genes: bool,
) -> np.ndarray:
    if control_gene_sets.shape[0] == 0:
        return np.zeros((0, X_log.shape[0]), dtype=float)
    out = np.zeros((control_gene_sets.shape[0], X_log.shape[0]), dtype=float)
    for i, idx in enumerate(control_gene_sets):
        Xc = take_dense_columns(X_log, idx)
        if zscore_genes and Xc.shape[1] > 0:
            mu = Xc.mean(axis=0, keepdims=True)
            sd = Xc.std(axis=0, keepdims=True) + 1e-12
            Xc = (Xc - mu) / sd
        out[i] = _weighted_score(Xc, weights, positive_clip=positive_clip)
    return out


def _mean_abs_corr_to_trait_genes(
    X_log,
    gene_indices: np.ndarray,
    *,
    chunk_size: int = 1024,
    max_reference_genes: int = TRAIT_CORRELATION_REFERENCE_CAP,
) -> np.ndarray:
    """Approximate correlation matching against top trait-prior genes."""
    n_genes = int(X_log.shape[1])
    if len(gene_indices) == 0:
        return np.zeros(n_genes, dtype=float)
    reference_indices = np.asarray(gene_indices[:max_reference_genes], dtype=int)
    trait_expr = _standardize_columns(take_dense_columns(X_log, reference_indices))
    out = np.zeros(n_genes, dtype=float)
    n_spots = max(1, int(X_log.shape[0]))
    denom = float(n_spots)
    for start in range(0, n_genes, int(chunk_size)):
        stop = min(n_genes, start + int(chunk_size))
        idx = np.arange(start, stop, dtype=int)
        block = _standardize_columns(take_dense_columns(X_log, idx))
        corr = (block.T @ trait_expr) / denom
        out[start:stop] = np.mean(np.abs(corr), axis=1)
    if len(reference_indices) > 1:
        g = float(len(reference_indices))
        out[reference_indices] = np.maximum(
            (out[reference_indices] * g - 1.0) / (g - 1.0), 0.0
        )
    out[~np.isfinite(out)] = 0.0
    return out


def _standardize_columns(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.shape[1] == 0:
        return arr
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    return (arr - mu) / (sd + 1e-12)


def _resolve_p_column(trait_table: pd.DataFrame, trait: TraitSpec) -> str | None:
    if trait.p_col is not None:
        if trait.p_col not in trait_table.columns:
            raise KeyError(f"Trait {trait.name!r} missing p-value column {trait.p_col!r}.")
        return trait.p_col
    lookup = {c.upper(): c for c in trait_table.columns}
    for key in ["P", "PVAL", "P_VALUE", "PVALUE", "PVAL_NOMINAL"]:
        if key in lookup:
            return lookup[key]
    return None


def _derive_unsigned_weights(raw_scores: np.ndarray, p_values: np.ndarray, mode: str) -> np.ndarray:
    mode_norm = str(mode).lower()
    if mode_norm == "neg_log10_p":
        finite_p = np.isfinite(p_values)
        if finite_p.any():
            if not finite_p.all() or np.any((p_values < 0) | (p_values > 1)):
                raise ValueError(
                    "P values must be complete and within [0, 1]. "
                    "Supply complete P values or select unsigned_weight_mode: abs_score."
                )
            return -np.log10(np.clip(p_values, 1e-300, 1.0))
        return np.abs(raw_scores)
    if mode_norm == "abs_score":
        return np.abs(raw_scores)
    if mode_norm == "raw":
        return raw_scores
    raise ValueError(
        "Trait unsigned_weight_mode must be one of: neg_log10_p, abs_score, raw."
    )
