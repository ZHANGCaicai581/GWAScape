"""Memory-bounded exact permutation inference for multiscale trait fields.

The implementation uses two deterministic passes over matched control gene
sets. It never materializes a null-by-spot-by-scale tensor. The second pass
uses the same leave-one-out null standardization as :mod:`field`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping
import hashlib
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gwas2spatial import bh_fdr

from .config import FieldConfig
from .field import ScaleFieldResult, TraitFieldResult, _stabilize_null_std


@dataclass
class StreamingPermutationResult:
    fields: TraitFieldResult
    region_summary: pd.DataFrame
    region_null_max_pos: np.ndarray
    rank_tail_summary: pd.DataFrame
    rank_tail_null_log2_or: np.ndarray
    audit: Dict[str, object]


def score_control_batch(
    X_log: sp.spmatrix | np.ndarray,
    control_gene_sets: np.ndarray,
    weights: np.ndarray,
    gene_mean: np.ndarray,
    gene_sd: np.ndarray,
    *,
    zscore_genes: bool,
    positive_clip: bool,
    score_adjustment_design: np.ndarray | None = None,
) -> np.ndarray:
    """Return transformed control scores with shape ``spots x controls``."""
    sets = np.asarray(control_gene_sets, dtype=np.int64)
    weights = np.asarray(weights, dtype=float).ravel()
    if sets.ndim != 2 or sets.shape[1] != weights.size:
        raise ValueError("control_gene_sets must be controls x len(weights).")
    if sets.size == 0:
        return np.zeros((X_log.shape[0], 0), dtype=float)
    if sets.min() < 0 or sets.max() >= X_log.shape[1]:
        raise IndexError("A control gene index is outside the expression matrix.")

    n_batch, n_set = sets.shape
    rows = sets.ravel()
    cols = np.repeat(np.arange(n_batch, dtype=np.int64), n_set)
    data = np.tile(weights, n_batch).astype(float, copy=False)
    center = np.zeros(n_batch, dtype=float)
    if zscore_genes:
        sd = np.maximum(np.asarray(gene_sd, dtype=float)[rows], 1e-12)
        data = data / sd
        center = np.add.reduceat(
            data * np.asarray(gene_mean, dtype=float)[rows],
            np.arange(0, rows.size, n_set),
        )
    weight_matrix = sp.csc_matrix(
        (data, (rows, cols)), shape=(X_log.shape[1], n_batch)
    )
    if sp.issparse(X_log):
        raw = (X_log @ weight_matrix).toarray()
    else:
        raw = np.asarray(X_log, dtype=float) @ weight_matrix.toarray()
    raw = (np.asarray(raw, dtype=float) - center[None, :]) / (
        np.sum(np.abs(weights)) + 1e-12
    )

    median = np.median(raw, axis=0)
    mad = 1.4826 * np.median(np.abs(raw - median[None, :]), axis=0) + 1e-12
    score = np.zeros_like(raw, dtype=float)
    valid = mad >= 1e-9
    if np.any(valid):
        score[:, valid] = (raw[:, valid] - median[None, valid]) / mad[None, valid]
    if positive_clip:
        np.maximum(score, 0.0, out=score)
    if score_adjustment_design is not None:
        design = np.asarray(score_adjustment_design, dtype=float)
        if design.ndim != 2 or design.shape[0] != score.shape[0]:
            raise ValueError(
                "score_adjustment_design must have one row per spatial observation."
            )
        beta = np.linalg.pinv(design) @ score
        score = score - design @ beta
        median = np.median(score, axis=0)
        mad = 1.4826 * np.median(np.abs(score - median[None, :]), axis=0) + 1e-12
        adjusted = np.zeros_like(score, dtype=float)
        valid = mad >= 1e-9
        if np.any(valid):
            adjusted[:, valid] = (
                score[:, valid] - median[None, valid]
            ) / mad[None, valid]
        score = adjusted
    return score


def infer_streaming_multiscale_fields(
    *,
    X_log: sp.spmatrix | np.ndarray,
    control_gene_sets: np.ndarray,
    weights: np.ndarray,
    gene_mean: np.ndarray,
    gene_sd: np.ndarray,
    observed_score: np.ndarray,
    random_walk: sp.csr_matrix,
    scales: list[int],
    cfg: FieldConfig,
    region_masks: Mapping[str, np.ndarray] | None = None,
    batch_size: int = 32,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = 20,
    progress: Callable[[str], None] | None = None,
    score_adjustment_design: np.ndarray | None = None,
    rank_group_masks: Mapping[str, np.ndarray] | None = None,
    rank_tail_thresholds: list[float] | None = None,
) -> StreamingPermutationResult:
    """Run exact two-pass empirical inference with bounded memory."""
    controls = np.asarray(control_gene_sets, dtype=np.int32)
    n_null = int(controls.shape[0])
    n_spots = int(X_log.shape[0])
    if n_null < 3:
        raise ValueError("Streaming leave-one-out inference requires at least 3 null sets.")
    if observed_score.shape[0] != n_spots or random_walk.shape != (n_spots, n_spots):
        raise ValueError("Observed score, expression matrix, and graph are not aligned.")
    if score_adjustment_design is not None:
        score_adjustment_design = np.asarray(score_adjustment_design, dtype=float)
        if score_adjustment_design.ndim != 2 or score_adjustment_design.shape[0] != n_spots:
            raise ValueError(
                "score_adjustment_design must have one row per spatial observation."
            )
    scales = sorted({int(x) for x in scales})
    if not scales or scales[0] < 0:
        raise ValueError("scales must contain non-negative integers.")
    batch_size = max(1, int(batch_size))
    checkpoint_every = max(1, int(checkpoint_every))
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    observed_fields = _diffuse_selected(random_walk, observed_score[:, None], scales)
    observed_fields = {m: value[:, 0] for m, value in observed_fields.items()}
    signature = _signature(controls, weights, scales, n_spots)
    first = _run_first_pass(
        X_log=X_log,
        controls=controls,
        weights=weights,
        gene_mean=gene_mean,
        gene_sd=gene_sd,
        observed_fields=observed_fields,
        random_walk=random_walk,
        scales=scales,
        cfg=cfg,
        batch_size=batch_size,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        signature=signature,
        progress=progress,
        score_adjustment_design=score_adjustment_design,
    )

    scale_results: Dict[int, ScaleFieldResult] = {}
    z_by_scale: Dict[int, np.ndarray] = {}
    for i, scale in enumerate(scales):
        null_mean = first["sum"][i] / float(n_null)
        variance = np.maximum(first["sum_sq"][i] / float(n_null) - null_mean**2, 0.0)
        null_std, floor, low_variance = _stabilize_null_std(np.sqrt(variance))
        observed = observed_fields[scale]
        z = (observed - null_mean) / null_std
        p = (1.0 + first["upper"][i]) / (n_null + 1.0)
        p_lower = (1.0 + first["lower"][i]) / (n_null + 1.0)
        q = bh_fdr(p)
        q_lower = bh_fdr(p_lower)
        z_by_scale[scale] = z
        scale_results[scale] = ScaleFieldResult(
            scale=scale,
            observed=observed,
            null_mean=null_mean,
            null_std=null_std,
            null_std_floor=float(floor),
            low_variance_spots=int(low_variance),
            p_value=p,
            q_value=q,
            p_value_lower=p_lower,
            q_value_lower=q_lower,
            z_value=z,
            hotspot=((q <= cfg.fdr) & (z > 0)).astype(int),
            coldspot=((q_lower <= cfg.fdr) & (z < 0)).astype(int),
        )

    z_matrix = np.vstack([z_by_scale[m] for m in scales])
    best_idx = np.argmax(z_matrix, axis=0)
    best_z = z_matrix[best_idx, np.arange(n_spots)]
    best_scale = np.asarray(scales, dtype=int)[best_idx]
    region_names, region_matrix = _region_matrix(region_masks, n_spots)
    observed_region = (
        np.vstack([region_matrix @ z_by_scale[m] for m in scales])
        if region_names
        else np.zeros((len(scales), 0), dtype=float)
    )
    observed_region_best = observed_region.max(axis=0) if region_names else np.zeros(0)
    observed_region_scale = (
        np.asarray(scales, dtype=int)[np.argmax(observed_region, axis=0)]
        if region_names
        else np.zeros(0, dtype=int)
    )
    rank_group_names, rank_group_matrix = _rank_group_matrix(rank_group_masks, n_spots)
    rank_tail_thresholds = sorted({float(value) for value in (rank_tail_thresholds or [])})
    if any(value <= 0 or value >= 1 for value in rank_tail_thresholds):
        raise ValueError("rank_tail_thresholds must be in (0, 1).")
    observed_rank_log2_or = _rank_tail_log2_or(
        best_z[:, None], rank_group_matrix, rank_tail_thresholds
    )[0]

    second = _run_second_pass(
        X_log=X_log,
        controls=controls,
        weights=weights,
        gene_mean=gene_mean,
        gene_sd=gene_sd,
        random_walk=random_walk,
        scales=scales,
        cfg=cfg,
        batch_size=batch_size,
        sums=first["sum"],
        sums_sq=first["sum_sq"],
        floors=np.array([scale_results[m].null_std_floor for m in scales]),
        best_z=best_z,
        region_matrix=region_matrix,
        observed_region_best=observed_region_best,
        checkpoint_dir=checkpoint_dir,
        checkpoint_every=checkpoint_every,
        signature=signature,
        progress=progress,
        score_adjustment_design=score_adjustment_design,
        rank_group_matrix=rank_group_matrix,
        rank_tail_thresholds=rank_tail_thresholds,
    )
    best_p = (1.0 + second["best_upper"]) / (n_null + 1.0)
    best_q = bh_fdr(best_p)
    best_table = pd.DataFrame(
        {
            "best_scale": best_scale,
            "best_z": best_z,
            "best_p": best_p,
            "best_q": best_q,
            "hotspot_best": ((best_q <= cfg.fdr) & (best_z > 0)).astype(int),
            "best_scale_pos": best_scale,
            "best_z_pos": best_z,
            "best_p_pos": best_p,
            "best_q_pos": best_q,
        }
    )
    summary = pd.DataFrame(
        [
            {
                "scale": m,
                "mean_observed": float(scale_results[m].observed.mean()),
                "mean_null": float(scale_results[m].null_mean.mean()),
                "mean_z": float(scale_results[m].z_value.mean()),
                "max_z": float(scale_results[m].z_value.max()),
                "n_hotspots": int(scale_results[m].hotspot.sum()),
                "null_std_floor": float(scale_results[m].null_std_floor),
                "low_variance_spots": int(scale_results[m].low_variance_spots),
            }
            for m in scales
        ]
    )
    fields = TraitFieldResult(
        field_name="trait_field_streaming_exact",
        scale_results=scale_results,
        summary_table=summary,
        best_scale_table=best_table,
        null_z_by_scale={},
    )

    if region_names:
        region_p = (1.0 + second["region_upper"]) / (n_null + 1.0)
        region_summary = pd.DataFrame(
            {
                "region_label": region_names,
                "n_spots": np.asarray(region_matrix.getnnz(axis=1), dtype=int),
                "region_best_scale_pos": observed_region_scale,
                "mean_z": observed_region_best,
                "region_p_cross_scale_pos": region_p,
                "region_q_cross_scale_pos": bh_fdr(region_p),
                "region_p_method": "exact_streaming_cross_scale_max_mean_loo_z",
            }
        )
    else:
        region_summary = pd.DataFrame()

    rank_rows = []
    for threshold_index, threshold in enumerate(rank_tail_thresholds):
        for group_index, group_name in enumerate(rank_group_names):
            observed_value = float(observed_rank_log2_or[threshold_index, group_index])
            null_values = second["rank_tail_null_log2_or"][:, threshold_index, group_index]
            finite = np.isfinite(null_values)
            values = null_values[finite]
            rank_rows.append(
                {
                    "group": group_name,
                    "threshold": float(threshold),
                    "observed_log2_or": observed_value,
                    "observed_or": float(np.power(2.0, observed_value)),
                    "n_null": int(values.size),
                    "empirical_p_upper": (
                        float((1.0 + np.sum(values >= observed_value)) / (values.size + 1.0))
                        if values.size
                        else np.nan
                    ),
                    "null_log2_or_mean": float(np.mean(values)) if values.size else np.nan,
                    "null_log2_or_sd": float(np.std(values, ddof=1)) if values.size > 1 else np.nan,
                }
            )
    rank_tail_summary = pd.DataFrame(rank_rows)
    if not rank_tail_summary.empty:
        rank_tail_summary["empirical_q_upper"] = bh_fdr(
            rank_tail_summary["empirical_p_upper"].to_numpy(dtype=float)
        )

    audit = {
        "algorithm": "two_pass_streaming_exact",
        "n_null": n_null,
        "batch_size": batch_size,
        "scales": scales,
        "loo_null_standardization": True,
        "observed_and_null_use_identical_score_transform": True,
        "positive_clip": bool(cfg.positive_clip),
        "zscore_genes": bool(cfg.zscore_genes),
        "score_adjustment_covariates_applied": bool(score_adjustment_design is not None),
        "score_adjustment_design_columns": (
            int(score_adjustment_design.shape[1])
            if score_adjustment_design is not None
            else 0
        ),
        "rank_tail_group_names": rank_group_names,
        "rank_tail_thresholds": rank_tail_thresholds,
        "rank_tail_null_saved": bool(rank_group_names and rank_tail_thresholds),
        "signature": signature,
    }
    return StreamingPermutationResult(
        fields=fields,
        region_summary=region_summary,
        region_null_max_pos=second["region_null_max"],
        rank_tail_summary=rank_tail_summary,
        rank_tail_null_log2_or=second["rank_tail_null_log2_or"],
        audit=audit,
    )


def _run_first_pass(**kwargs) -> Dict[str, np.ndarray]:
    controls = kwargs["controls"]
    scales = kwargs["scales"]
    n_spots = kwargs["X_log"].shape[0]
    checkpoint = _load_checkpoint(kwargs["checkpoint_dir"], "pass1", kwargs["signature"])
    if checkpoint is None:
        start = 0
        sums = np.zeros((len(scales), n_spots), dtype=np.float64)
        sums_sq = np.zeros_like(sums)
        upper = np.zeros((len(scales), n_spots), dtype=np.int32)
        lower = np.zeros_like(upper)
    else:
        start = int(checkpoint["next_index"])
        sums, sums_sq = checkpoint["sum"], checkpoint["sum_sq"]
        upper, lower = checkpoint["upper"], checkpoint["lower"]
    for batch_no, lo in enumerate(range(start, controls.shape[0], kwargs["batch_size"]), start=1):
        hi = min(controls.shape[0], lo + kwargs["batch_size"])
        score = score_control_batch(
            kwargs["X_log"], controls[lo:hi], kwargs["weights"], kwargs["gene_mean"],
            kwargs["gene_sd"], zscore_genes=kwargs["cfg"].zscore_genes,
            positive_clip=kwargs["cfg"].positive_clip,
            score_adjustment_design=kwargs["score_adjustment_design"],
        )
        for i, (scale, value) in enumerate(
            _iter_diffused_selected(kwargs["random_walk"], score, scales)
        ):
            sums[i] += value.sum(axis=1)
            sums_sq[i] += np.square(value).sum(axis=1)
            upper[i] += np.sum(value >= kwargs["observed_fields"][scale][:, None], axis=1)
            lower[i] += np.sum(value <= kwargs["observed_fields"][scale][:, None], axis=1)
        if kwargs["progress"]:
            kwargs["progress"](f"pass1 {hi}/{controls.shape[0]}")
        if kwargs["checkpoint_dir"] is not None and (
            batch_no % kwargs["checkpoint_every"] == 0 or hi == controls.shape[0]
        ):
            _save_checkpoint(
                kwargs["checkpoint_dir"], "pass1", kwargs["signature"], hi,
                sum=sums, sum_sq=sums_sq, upper=upper, lower=lower,
            )
    return {"sum": sums, "sum_sq": sums_sq, "upper": upper, "lower": lower}


def _run_second_pass(**kwargs) -> Dict[str, np.ndarray]:
    controls = kwargs["controls"]
    n_spots = kwargs["X_log"].shape[0]
    n_regions = kwargs["region_matrix"].shape[0]
    n_rank_groups = kwargs["rank_group_matrix"].shape[0]
    n_rank_thresholds = len(kwargs["rank_tail_thresholds"])
    checkpoint = _load_checkpoint(kwargs["checkpoint_dir"], "pass2", kwargs["signature"])
    if checkpoint is None:
        start = 0
        best_upper = np.zeros(n_spots, dtype=np.int32)
        region_upper = np.zeros(n_regions, dtype=np.int32)
        region_null_max = np.empty((controls.shape[0], n_regions), dtype=np.float32)
        rank_tail_null_log2_or = np.empty(
            (controls.shape[0], n_rank_thresholds, n_rank_groups), dtype=np.float32
        )
    else:
        start = int(checkpoint["next_index"])
        best_upper = checkpoint["best_upper"]
        region_upper = checkpoint["region_upper"]
        region_null_max = checkpoint["region_null_max"]
        rank_tail_null_log2_or = checkpoint.get(
            "rank_tail_null_log2_or",
            np.empty((controls.shape[0], n_rank_thresholds, n_rank_groups), dtype=np.float32),
        )
    total = float(controls.shape[0])
    for batch_no, lo in enumerate(range(start, controls.shape[0], kwargs["batch_size"]), start=1):
        hi = min(controls.shape[0], lo + kwargs["batch_size"])
        score = score_control_batch(
            kwargs["X_log"], controls[lo:hi], kwargs["weights"], kwargs["gene_mean"],
            kwargs["gene_sd"], zscore_genes=kwargs["cfg"].zscore_genes,
            positive_clip=kwargs["cfg"].positive_clip,
            score_adjustment_design=kwargs["score_adjustment_design"],
        )
        batch_max = np.full((n_spots, hi - lo), -np.inf, dtype=float)
        region_max = np.full((n_regions, hi - lo), -np.inf, dtype=float)
        for i, (scale, value) in enumerate(
            _iter_diffused_selected(kwargs["random_walk"], score, kwargs["scales"])
        ):
            loo_n = total - 1.0
            loo_mean = (kwargs["sums"][i, :, None] - value) / loo_n
            loo_second = (kwargs["sums_sq"][i, :, None] - np.square(value)) / loo_n
            loo_var = np.maximum(loo_second - np.square(loo_mean), 0.0)
            loo_sd = np.maximum(np.sqrt(loo_var), kwargs["floors"][i])
            null_z = (value - loo_mean) / loo_sd
            np.maximum(batch_max, null_z, out=batch_max)
            if n_regions:
                np.maximum(region_max, kwargs["region_matrix"] @ null_z, out=region_max)
        best_upper += np.sum(batch_max >= kwargs["best_z"][:, None], axis=1)
        if n_regions:
            region_upper += np.sum(
                region_max >= kwargs["observed_region_best"][:, None], axis=1
            )
            region_null_max[lo:hi] = region_max.T.astype(np.float32)
        if n_rank_groups and n_rank_thresholds:
            rank_tail_null_log2_or[lo:hi] = _rank_tail_log2_or(
                batch_max,
                kwargs["rank_group_matrix"],
                kwargs["rank_tail_thresholds"],
            ).astype(np.float32)
        if kwargs["progress"]:
            kwargs["progress"](f"pass2 {hi}/{controls.shape[0]}")
        if kwargs["checkpoint_dir"] is not None and (
            batch_no % kwargs["checkpoint_every"] == 0 or hi == controls.shape[0]
        ):
            _save_checkpoint(
                kwargs["checkpoint_dir"], "pass2", kwargs["signature"], hi,
                best_upper=best_upper, region_upper=region_upper,
                region_null_max=region_null_max,
                rank_tail_null_log2_or=rank_tail_null_log2_or,
            )
    return {
        "best_upper": best_upper,
        "region_upper": region_upper,
        "region_null_max": region_null_max,
        "rank_tail_null_log2_or": rank_tail_null_log2_or,
    }


def _rank_group_matrix(
    group_masks: Mapping[str, np.ndarray] | None,
    n_spots: int,
) -> tuple[list[str], np.ndarray]:
    if not group_masks:
        return [], np.zeros((0, n_spots), dtype=bool)
    names = list(group_masks)
    matrix = np.vstack([np.asarray(group_masks[name], dtype=bool) for name in names])
    if matrix.shape[1] != n_spots:
        raise ValueError("Every rank group mask must have one value per spatial observation.")
    if np.any(matrix.sum(axis=0) > 1):
        raise ValueError("Rank group masks must be mutually exclusive.")
    if np.any(matrix.sum(axis=1) == 0):
        raise ValueError("Rank group masks must not be empty.")
    return names, matrix


def _rank_tail_log2_or(
    values: np.ndarray,
    group_matrix: np.ndarray,
    thresholds: list[float],
) -> np.ndarray:
    """Return batch x threshold x group upper-tail log2 odds ratios."""
    values = np.asarray(values, dtype=float)
    groups = np.asarray(group_matrix, dtype=bool)
    if values.ndim != 2 or groups.ndim != 2 or values.shape[0] != groups.shape[1]:
        raise ValueError("values and group_matrix are not spot-aligned.")
    n_batch = values.shape[1]
    if groups.shape[0] == 0 or not thresholds:
        return np.empty((n_batch, len(thresholds), groups.shape[0]), dtype=float)
    universe = groups.any(axis=0) & np.isfinite(values).all(axis=1)
    universe_values = values[universe]
    universe_groups = groups[:, universe]
    n_total = int(universe_values.shape[0])
    if n_total == 0:
        raise ValueError("Rank-tail universe contains no finite labeled observations.")
    group_sizes = universe_groups.sum(axis=1).astype(float)
    output = np.empty((n_batch, len(thresholds), groups.shape[0]), dtype=float)
    columns = np.arange(n_batch)[None, :]
    for threshold_index, threshold in enumerate(thresholds):
        k = max(1, int(np.ceil(n_total * float(threshold))))
        selected_indices = np.argpartition(-universe_values, kth=k - 1, axis=0)[:k]
        selected = np.zeros_like(universe_values, dtype=bool)
        selected[selected_indices, columns] = True
        selected_in_group = universe_groups.astype(np.int32) @ selected.astype(np.int32)
        a = selected_in_group.astype(float)
        b = group_sizes[:, None] - a
        c = float(k) - a
        d = float(n_total - k) - b
        correction = (a == 0) | (b == 0) | (c == 0) | (d == 0)
        aa = a + 0.5 * correction
        bb = b + 0.5 * correction
        cc = c + 0.5 * correction
        dd = d + 0.5 * correction
        output[:, threshold_index, :] = np.log2(((aa * dd) / (bb * cc)).T)
    return output


def _diffuse_selected(
    random_walk: sp.csr_matrix, values: np.ndarray, scales: list[int]
) -> Dict[int, np.ndarray]:
    selected = set(scales)
    current = np.asarray(values, dtype=float)
    out: Dict[int, np.ndarray] = {}
    if 0 in selected:
        out[0] = current.copy()
    for step in range(1, max(scales) + 1):
        current = np.asarray(random_walk @ current, dtype=float)
        if step in selected:
            out[step] = current.copy()
    return out


def _iter_diffused_selected(random_walk, values, scales):
    """Yield requested scales in order while retaining only one field matrix."""
    selected = set(scales)
    current = np.asarray(values, dtype=float)
    if 0 in selected:
        yield 0, current
    for step in range(1, max(scales) + 1):
        current = np.asarray(random_walk @ current, dtype=float)
        if step in selected:
            yield step, current


def _region_matrix(
    region_masks: Mapping[str, np.ndarray] | None, n_spots: int
) -> tuple[list[str], sp.csr_matrix]:
    if not region_masks:
        return [], sp.csr_matrix((0, n_spots), dtype=float)
    names = list(region_masks)
    rows, cols, data = [], [], []
    for i, name in enumerate(names):
        mask = np.asarray(region_masks[name], dtype=bool)
        if mask.shape != (n_spots,) or not np.any(mask):
            raise ValueError(f"Invalid or empty region mask: {name}")
        idx = np.flatnonzero(mask)
        rows.extend([i] * idx.size)
        cols.extend(idx.tolist())
        data.extend([1.0 / idx.size] * idx.size)
    return names, sp.csr_matrix((data, (rows, cols)), shape=(len(names), n_spots))


def _signature(controls: np.ndarray, weights: np.ndarray, scales: list[int], n_spots: int) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(controls).view(np.uint8))
    digest.update(np.ascontiguousarray(weights).view(np.uint8))
    digest.update(json.dumps({"scales": scales, "n_spots": n_spots}, sort_keys=True).encode())
    return digest.hexdigest()


def _save_checkpoint(directory: Path, name: str, signature: str, next_index: int, **arrays) -> None:
    path = directory / f"{name}.npz"
    tmp = directory / f".{name}.{os.getpid()}.tmp.npz"
    np.savez(tmp, signature=np.array(signature), next_index=np.array(next_index), **arrays)
    os.replace(tmp, path)


def _load_checkpoint(directory: Path | None, name: str, signature: str):
    if directory is None:
        return None
    path = directory / f"{name}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["signature"].item()) != signature:
            raise ValueError(f"Checkpoint signature mismatch: {path}")
        return {key: data[key].copy() for key in data.files}
