from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from gwas2spatial_v2.config import FieldConfig
from gwas2spatial_v2.field import infer_multiscale_fields
from gwas2spatial_v2.streaming_permutation import (
    infer_streaming_multiscale_fields,
    score_control_batch,
)
from gwas2spatial_v2.trait_prior import (
    _control_score_matrix,
    _residualize_score_matrix,
    _weighted_score,
)


def test_streaming_matches_materialized_exact_inference(tmp_path):
    rng = np.random.default_rng(7)
    x = sp.csr_matrix(rng.poisson(1.3, size=(31, 18)).astype(float))
    controls = np.vstack([rng.choice(18, size=4, replace=False) for _ in range(19)])
    weights = np.array([0.4, 0.9, 1.7, 2.2])
    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean**2
    sd = np.sqrt(np.maximum(variance, 0.0))

    batch = score_control_batch(
        x, controls, weights, mean, sd, zscore_genes=True, positive_clip=False
    )
    materialized = _control_score_matrix(
        x, controls, weights, positive_clip=False, zscore_genes=True
    )
    np.testing.assert_allclose(batch.T, materialized, rtol=1e-9, atol=1e-9)

    adjacency = sp.diags([np.ones(30), np.ones(30)], [-1, 1], shape=(31, 31), format="csr")
    adjacency = adjacency + sp.eye(31, format="csr")
    walk = sp.diags(1.0 / np.asarray(adjacency.sum(axis=1)).ravel()) @ adjacency
    observed_idx = np.array([1, 4, 8, 12])
    observed_x = x[:, observed_idx].toarray()
    observed_x = (observed_x - observed_x.mean(axis=0)) / (observed_x.std(axis=0) + 1e-12)
    observed = _weighted_score(observed_x, weights, positive_clip=False)
    cfg = FieldConfig(scales=[0, 1, 2], positive_clip=False, test_directions="positive")

    expected = infer_multiscale_fields(observed, materialized, walk.tocsr(), cfg.scales, cfg)
    result = infer_streaming_multiscale_fields(
        X_log=x,
        control_gene_sets=controls,
        weights=weights,
        gene_mean=mean,
        gene_sd=sd,
        observed_score=observed,
        random_walk=walk.tocsr(),
        scales=cfg.scales,
        cfg=cfg,
        region_masks={"left": np.arange(31) < 15, "right": np.arange(31) >= 15},
        batch_size=5,
        checkpoint_dir=tmp_path,
        checkpoint_every=2,
        rank_group_masks={"left": np.arange(31) < 15, "right": np.arange(31) >= 15},
        rank_tail_thresholds=[0.1, 0.2],
    )
    for scale in cfg.scales:
        got = result.fields.scale_results[scale]
        want = expected.scale_results[scale]
        np.testing.assert_allclose(got.null_mean, want.null_mean, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got.null_std, want.null_std, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got.z_value, want.z_value, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got.p_value, want.p_value)
    np.testing.assert_allclose(
        result.fields.best_scale_table["best_p_pos"],
        expected.best_scale_table["best_p_pos"],
    )
    assert result.region_null_max_pos.shape == (19, 2)
    assert result.rank_tail_null_log2_or.shape == (19, 2, 2)
    assert result.rank_tail_summary.shape[0] == 4
    assert set(result.rank_tail_summary["group"]) == {"left", "right"}


def test_streaming_rank_tail_or_matches_materialized_null_max(tmp_path):
    rng = np.random.default_rng(41)
    x = sp.csr_matrix(rng.poisson(1.2, size=(25, 15)).astype(float))
    controls = np.vstack([rng.choice(15, size=4, replace=False) for _ in range(13)])
    weights = np.array([0.3, 0.8, 1.2, 1.9])
    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean**2
    sd = np.sqrt(np.maximum(variance, 0.0))
    materialized = _control_score_matrix(
        x, controls, weights, positive_clip=False, zscore_genes=True
    )
    observed_idx = np.array([0, 3, 7, 11])
    observed_x = x[:, observed_idx].toarray()
    observed_x = (observed_x - observed_x.mean(axis=0)) / (observed_x.std(axis=0) + 1e-12)
    observed = _weighted_score(observed_x, weights, positive_clip=False)
    adjacency = sp.diags([np.ones(24), np.ones(24)], [-1, 1], shape=(25, 25), format="csr") + sp.eye(25, format="csr")
    walk = sp.diags(1.0 / np.asarray(adjacency.sum(axis=1)).ravel()) @ adjacency
    cfg = FieldConfig(scales=[0, 1, 2], positive_clip=False, test_directions="positive")
    expected = infer_multiscale_fields(observed, materialized, walk.tocsr(), cfg.scales, cfg)
    result = infer_streaming_multiscale_fields(
        X_log=x,
        control_gene_sets=controls,
        weights=weights,
        gene_mean=mean,
        gene_sd=sd,
        observed_score=observed,
        random_walk=walk.tocsr(),
        scales=cfg.scales,
        cfg=cfg,
        batch_size=4,
        checkpoint_dir=tmp_path,
        rank_group_masks={"left": np.arange(25) < 12, "right": np.arange(25) >= 12},
        rank_tail_thresholds=[0.2],
    )
    null_max = np.max(
        np.stack([expected.null_z_by_scale[scale] for scale in cfg.scales], axis=0),
        axis=0,
    ).T
    from gwas2spatial_v2.streaming_permutation import _rank_group_matrix, _rank_tail_log2_or

    _, group_matrix = _rank_group_matrix(
        {"left": np.arange(25) < 12, "right": np.arange(25) >= 12}, 25
    )
    expected_or = _rank_tail_log2_or(null_max, group_matrix, [0.2])
    np.testing.assert_allclose(result.rank_tail_null_log2_or, expected_or, rtol=1e-6, atol=1e-6)


def test_streaming_control_scores_match_covariate_adjusted_materialized_scores():
    rng = np.random.default_rng(19)
    x = sp.csr_matrix(rng.poisson(1.1, size=(29, 16)).astype(float))
    controls = np.vstack([rng.choice(16, size=5, replace=False) for _ in range(11)])
    weights = np.array([0.2, 0.5, 0.9, 1.3, 2.0])
    mean = np.asarray(x.mean(axis=0)).ravel()
    variance = np.asarray(x.multiply(x).mean(axis=0)).ravel() - mean**2
    sd = np.sqrt(np.maximum(variance, 0.0))
    covariate = np.linspace(-1.0, 1.0, x.shape[0])
    design = np.column_stack([np.ones(x.shape[0]), covariate])

    expected = _residualize_score_matrix(
        _control_score_matrix(
            x,
            controls,
            weights,
            positive_clip=False,
            zscore_genes=True,
        ),
        design,
    )
    observed = score_control_batch(
        x,
        controls,
        weights,
        mean,
        sd,
        zscore_genes=True,
        positive_clip=False,
        score_adjustment_design=design,
    )
    np.testing.assert_allclose(observed.T, expected, rtol=1e-9, atol=1e-9)
