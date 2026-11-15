"""
Shared statistical and parsing utilities for gwas2spatial.

Functions defined here are used across the enrichment pipeline and
Morse-Smale decomposer to avoid duplication.
"""

from __future__ import annotations

from typing import List

import numpy as np


# ------------------------------------------------------------------ #
# Robust statistics                                                    #
# ------------------------------------------------------------------ #

def mad(x: np.ndarray, c: float = 1.4826) -> float:
    """Median absolute deviation (scaled to approximate std for Gaussian data)."""
    med = np.median(x)
    return c * np.median(np.abs(x - med)) + 1e-12


def robust_zscore(
    x: np.ndarray,
    med: float | None = None,
    scale: float | None = None,
) -> np.ndarray:
    """MAD-based robust z-score. Returns zeros if scale is near zero."""
    if med is None:
        med = float(np.median(x))
    if scale is None:
        scale = mad(x)
    if scale < 1e-9:
        return np.zeros_like(x, dtype=float)
    return (x - med) / scale


def winsorize(x: np.ndarray, q_lo: float = 0.01, q_hi: float = 0.99) -> np.ndarray:
    """Clip array to [q_lo, q_hi] quantiles."""
    lo, hi = np.quantile(x, [q_lo, q_hi])
    return np.clip(x, lo, hi)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction. Returns q-values in the same order as input."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1.0)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


# ------------------------------------------------------------------ #
# CLI argument parsing helpers                                         #
# ------------------------------------------------------------------ #

def parse_float_list(s: str) -> List[float]:
    """Parse comma-separated string of floats. Returns empty list for empty string."""
    if not s:
        return []
    return [float(x) for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    """Parse comma-separated string of ints. Returns empty list for empty string."""
    if not s:
        return []
    return [int(x) for x in s.split(",") if x.strip()]
