from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from gwas2spatial import bh_fdr


CANONICAL_METHODS = (
    "full_cross_scale_calibration",
    "naive_observed_best_scale",
    "uncorrected_min_p",
    "bonferroni_scale_correction",
    "single_fixed_scale",
)
METHOD_ALIASES = {
    "full_cross_scale": "full_cross_scale_calibration",
    "naive_best_scale": "naive_observed_best_scale",
    "bonferroni_scale": "bonferroni_scale_correction",
}
METHODS = CANONICAL_METHODS + tuple(METHOD_ALIASES)


@dataclass(frozen=True)
class CalibrationResult:
    method: str
    statistic: np.ndarray
    p_value: np.ndarray
    q_value: np.ndarray
    best_scale: np.ndarray
    selection_rule: str
    scale_specific_p: np.ndarray
    scales: tuple[int, ...]


def empirical_upper_tail(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed, dtype=float).ravel()
    null = np.asarray(null, dtype=float)
    if null.ndim != 2 or null.shape[1] != observed.size:
        raise ValueError("null must have shape (n_null, n_spots).")
    if null.shape[0] == 0:
        return np.ones_like(observed)
    return (1.0 + np.sum(null >= observed[None, :], axis=0)) / (null.shape[0] + 1.0)


def calibrate_cross_scale(
    observed_z_by_scale: Mapping[int, np.ndarray],
    null_z_by_scale: Mapping[int, np.ndarray],
    *,
    method: str = "full_cross_scale",
    fixed_scale: int | None = None,
) -> CalibrationResult:
    """Calibrate a positive-tail best-scale statistic using matched null fields."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}.")
    canonical = METHOD_ALIASES.get(method, method)
    scales = sorted(int(scale) for scale in observed_z_by_scale)
    if not scales or set(scales) != {int(scale) for scale in null_z_by_scale}:
        raise ValueError("Observed and null scale keys must be identical and non-empty.")
    observed = np.vstack([np.asarray(observed_z_by_scale[s], dtype=float) for s in scales])
    null_arrays = [np.asarray(null_z_by_scale[s], dtype=float) for s in scales]
    n_spots = observed.shape[1]
    n_null = null_arrays[0].shape[0]
    if any(arr.shape != (n_null, n_spots) for arr in null_arrays):
        raise ValueError("All null fields must have shape (n_null, n_spots).")

    scale_specific_p = np.vstack(
        [empirical_upper_tail(observed[index], null_arrays[index]) for index in range(len(scales))]
    )
    best_index = np.argmax(observed, axis=0)
    spot_index = np.arange(n_spots)
    statistic = observed[best_index, spot_index]
    best_scale = np.asarray([scales[idx] for idx in best_index], dtype=int)

    if canonical == "full_cross_scale_calibration":
        null_statistic = np.maximum.reduce(null_arrays)
        p_value = empirical_upper_tail(statistic, null_statistic)
        selection_rule = "max_z_observed_and_max_z_each_null"
    elif canonical == "naive_observed_best_scale":
        null_statistic = np.empty((n_null, n_spots), dtype=float)
        for scale_index, scale in enumerate(scales):
            selected = best_index == scale_index
            null_statistic[:, selected] = null_arrays[scale_index][:, selected]
        p_value = empirical_upper_tail(statistic, null_statistic)
        selection_rule = "max_z_observed_then_fixed_selected_scale_null"
    elif canonical in {"uncorrected_min_p", "bonferroni_scale_correction"}:
        best_index = np.argmin(scale_specific_p, axis=0)
        p_value = scale_specific_p[best_index, spot_index]
        if canonical == "bonferroni_scale_correction":
            p_value = np.minimum(1.0, p_value * len(scales))
            selection_rule = "minimum_scale_p_bonferroni"
        else:
            selection_rule = "minimum_scale_p_uncorrected"
        statistic = observed[best_index, spot_index]
        best_scale = np.asarray([scales[idx] for idx in best_index], dtype=int)
    else:
        if fixed_scale is None:
            raise ValueError("fixed_scale is required for single_fixed_scale.")
        if int(fixed_scale) not in scales:
            raise ValueError(f"fixed_scale={fixed_scale} is not among tested scales {scales}.")
        scale_index = scales.index(int(fixed_scale))
        statistic = observed[scale_index].copy()
        p_value = scale_specific_p[scale_index].copy()
        best_scale = np.full(n_spots, int(fixed_scale), dtype=int)
        selection_rule = "pre_specified_single_scale"

    return CalibrationResult(
        method=method,
        statistic=statistic,
        p_value=p_value,
        q_value=bh_fdr(p_value),
        best_scale=best_scale,
        selection_rule=selection_rule,
        scale_specific_p=scale_specific_p,
        scales=tuple(scales),
    )
def negative_log_probability(values: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    """Return a finite base-10 negative-log probability transform."""
    probabilities = np.clip(np.asarray(values, dtype=float), floor, 1.0)
    return -np.log10(probabilities)
