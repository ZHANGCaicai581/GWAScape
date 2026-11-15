from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gwas2spatial_v2.config import CrossTraitConfig, RegionConfig  # noqa: E402
from gwas2spatial_v2.cross_trait import run_cross_trait_decomposition  # noqa: E402
from gwas2spatial_v2.field import ScaleFieldResult, TraitFieldResult  # noqa: E402
from gwas2spatial_v2.gene_stats import _compute_laplacian_energy_per_gene  # noqa: E402
from gwas2spatial_v2.regions import RegionDefinition, summarize_regions  # noqa: E402
from gwas2spatial_v2.trait_prior import _mean_abs_corr_to_trait_genes  # noqa: E402


def _scale_result(scale: int, z: np.ndarray, null_z: np.ndarray) -> ScaleFieldResult:
    p = (1.0 + np.sum(null_z >= z[None, :], axis=0)) / (null_z.shape[0] + 1.0)
    q = np.minimum(1.0, p * len(p))
    return ScaleFieldResult(
        scale=scale,
        observed=z,
        null_mean=np.zeros_like(z),
        null_std=np.ones_like(z),
        null_std_floor=1e-6,
        low_variance_spots=0,
        p_value=p,
        q_value=q,
        p_value_lower=1.0 - p,
        q_value_lower=np.minimum(1.0, (1.0 - p) * len(p)),
        z_value=z,
        hotspot=(q <= 0.05).astype(int),
        coldspot=np.zeros_like(q, dtype=int),
    )


def test_region_summary_adds_cross_scale_corrected_annotation_row():
    null0 = np.array([[0.0, 0.1, 0.0], [0.2, 0.1, 0.1], [0.1, 0.1, 0.0]])
    null1 = np.array([[0.2, 0.0, 0.1], [0.1, 0.1, 0.2], [0.0, 0.2, 0.1]])
    scale_results = {
        0: _scale_result(0, np.array([0.5, 0.6, -0.2]), null0),
        1: _scale_result(1, np.array([1.5, 1.4, -0.3]), null1),
    }
    fields = TraitFieldResult(
        field_name="trait_field",
        scale_results=scale_results,
        summary_table=pd.DataFrame(),
        best_scale_table=pd.DataFrame(),
        null_z_by_scale={0: null0, 1: null1},
    )
    regions = {
        "annotation::layer::L1": RegionDefinition(
            region_key="annotation::layer::L1",
            region_type="annotation",
            region_group="layer",
            region_label="L1",
            scale=None,
            mask=np.array([True, True, False]),
        )
    }

    out = summarize_regions("TRAIT", "unsigned", fields, regions, RegionConfig(cross_scale_region_correction=True))
    cross = out[out["scale_label"].eq("cross_scale")]
    assert len(cross) == 1
    row = cross.iloc[0]
    assert int(row["scale_corrected"]) == 1
    assert int(row["region_best_scale_pos"]) == 1
    assert row["region_p_method"] == "cross_scale_max_mean_z"
    assert np.isfinite(float(row["region_q_cross_scale_pos"]))
    assert float(row["region_score"]) >= 0.0


def test_cross_trait_uses_cross_scale_annotation_rows_and_row_standardizes():
    df = pd.DataFrame(
        {
            "trait": ["T1", "T1", "T2", "T2", "T1", "T2"],
            "view": ["unsigned"] * 6,
            "region_type": ["annotation"] * 6,
            "region_group": ["layer"] * 6,
            "region_label": ["A", "B", "A", "B", "A", "A"],
            "region_key": [
                "annotation::layer::A::cross_scale",
                "annotation::layer::B::cross_scale",
                "annotation::layer::A::cross_scale",
                "annotation::layer::B::cross_scale",
                "annotation::layer::A",
                "annotation::layer::A",
            ],
            "scale": [-1, -1, -1, -1, 0, 0],
            "scale_label": ["cross_scale", "cross_scale", "cross_scale", "cross_scale", "scale_0", "scale_0"],
            "mean_z": [1.0, 2.0, 10.0, 20.0, 100.0, 200.0],
        }
    )
    cfg = CrossTraitConfig(
        enabled=True,
        method="svd",
        n_components=1,
        matrix_value="mean_z",
        min_regions=2,
        annotation_scale_policy="cross_scale",
        row_standardize=True,
    )
    out = run_cross_trait_decomposition([df], cfg)
    assert out is not None
    matrix = out.matrix.set_index("trait")
    assert "annotation::layer::A" in matrix.columns
    assert "annotation::layer::A::scale_0" not in matrix.columns
    np.testing.assert_allclose(matrix.loc["T1"].to_numpy(dtype=float), [-1.0, 1.0], atol=1e-8)
    np.testing.assert_allclose(matrix.loc["T2"].to_numpy(dtype=float), [-1.0, 1.0], atol=1e-8)


def test_laplacian_energy_distinguishes_smooth_graph_signal():
    x_smooth = np.array([0.0, 0.0, 1.0, 1.0])
    x_rough = np.array([0.0, 1.0, 0.0, 1.0])
    X = sp.csr_matrix(np.column_stack([x_smooth, x_rough]))
    W = sp.csr_matrix(
        np.array(
            [
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=float,
        )
    )
    energy = _compute_laplacian_energy_per_gene(X, W)
    assert energy[0] < energy[1]


def test_trait_mean_abs_correlation_feature_prioritizes_correlated_gene():
    trait_a = np.array([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    trait_b = trait_a + 0.05
    correlated = trait_a * 1.2
    uncorrelated = np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0])
    X = sp.csr_matrix(np.column_stack([trait_a, trait_b, correlated, uncorrelated]))
    feat = _mean_abs_corr_to_trait_genes(X, np.array([0, 1], dtype=int))
    assert feat[2] > feat[3]
