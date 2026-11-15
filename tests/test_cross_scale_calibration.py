from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from gwas2spatial_v2.simulation.calibration import calibrate_cross_scale  # noqa: E402
from gwas2spatial import bh_fdr  # noqa: E402


def test_full_cross_scale_uses_null_maximum_for_every_replicate():
    observed = {0: np.array([2.7, 0.0]), 1: np.array([2.85, 2.5])}
    null = {
        0: np.array([[1.0, 1.0], [2.0, 1.0], [2.9, 2.0]]),
        1: np.array([[2.8, 1.0], [2.9, 2.0], [1.0, 2.2]]),
    }
    full = calibrate_cross_scale(observed, null, method="full_cross_scale")
    naive = calibrate_cross_scale(observed, null, method="naive_best_scale")
    np.testing.assert_array_equal(full.best_scale, np.array([1, 1]))
    assert full.p_value[0] == 0.75
    assert naive.p_value[0] == 0.5
    assert np.all(full.p_value >= naive.p_value)


def test_calibration_rejects_misaligned_scale_shapes():
    observed = {0: np.zeros(3), 1: np.zeros(3)}
    null = {0: np.zeros((4, 3)), 1: np.zeros((4, 2))}
    try:
        calibrate_cross_scale(observed, null)
    except ValueError as exc:
        assert "shape" in str(exc)
    else:
        raise AssertionError("Mismatched null shapes should fail.")


def test_all_scale_comparators_and_cross_scale_bh_are_explicit():
    observed = {0: np.array([1.0, 2.0]), 1: np.array([2.0, 1.0])}
    null = {
        0: np.array([[0.0, 1.0], [0.5, 2.5], [1.5, 0.0], [0.2, 1.2]]),
        1: np.array([[1.5, 0.0], [2.2, 0.5], [0.0, 1.5], [1.0, 0.2]]),
    }
    full = calibrate_cross_scale(observed, null, method="full_cross_scale_calibration")
    np.testing.assert_allclose(full.q_value, bh_fdr(full.p_value))
    fixed = calibrate_cross_scale(observed, null, method="single_fixed_scale", fixed_scale=0)
    np.testing.assert_array_equal(fixed.best_scale, np.zeros(2, dtype=int))
    minimum = calibrate_cross_scale(observed, null, method="uncorrected_min_p")
    bonferroni = calibrate_cross_scale(observed, null, method="bonferroni_scale_correction")
    np.testing.assert_allclose(bonferroni.p_value, np.minimum(1.0, minimum.p_value * 2))
