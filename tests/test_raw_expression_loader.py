from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from gwas2spatial_v2.config import ImageFeatureConfig, InputConfig
import gwas2spatial_v2.io_utils as io_utils


def test_load_sample_data_can_use_raw_counts_without_losing_spatial_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = sp.csr_matrix(np.array([[10, 0, 5], [0, 4, 1], [2, 2, 0]], dtype=float))
    logged_x = sp.csr_matrix(np.log1p(counts.toarray()))
    adata = ad.AnnData(
        X=logged_x,
        obs=pd.DataFrame(index=["spot_a", "spot_b", "spot_c"]),
        var=pd.DataFrame(
            {"feature_name": ["GENE_A", "GENE_B", "GENE_C"]},
            index=["ens_a", "ens_b", "ens_c"],
        ),
    )
    adata.obsm["spatial"] = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0]])
    raw = ad.AnnData(
        X=counts,
        var=pd.DataFrame(
            {"feature_name": ["GENE_A", "GENE_B", "GENE_C"]},
            index=["ens_a", "ens_b", "ens_c"],
        ),
    )
    adata.raw = raw
    path = tmp_path / "raw_loader_test.h5ad"
    adata.write_h5ad(path)

    class FakeScanpy:
        @staticmethod
        def read_h5ad(path: Path):
            return ad.read_h5ad(path)

        class pp:
            @staticmethod
            def normalize_total(adata, target_sum: float, inplace: bool = True) -> None:
                row_sum = np.asarray(adata.X.sum(axis=1)).ravel()
                scale = np.divide(
                    float(target_sum),
                    row_sum,
                    out=np.zeros_like(row_sum, dtype=float),
                    where=row_sum > 0,
                )
                if sp.issparse(adata.X):
                    adata.X = sp.diags(scale) @ adata.X
                else:
                    adata.X = adata.X * scale[:, None]

            @staticmethod
            def log1p(adata) -> None:
                if sp.issparse(adata.X):
                    adata.X = adata.X.copy()
                    adata.X.data = np.log1p(adata.X.data)
                else:
                    adata.X = np.log1p(adata.X)

    monkeypatch.setattr(io_utils, "_import_scanpy", lambda: FakeScanpy)
    sample = io_utils.load_sample_data(
        InputConfig(
            adata=path,
            spatial_key="spatial",
            expression_layer="raw",
            gene_name_column="feature_name",
            image_features=ImageFeatureConfig(enabled=False),
        )
    )

    expected = counts.toarray()
    expected = expected / expected.sum(axis=1, keepdims=True) * 1e4
    expected = np.log1p(expected)
    observed = sample.X_log.toarray() if sp.issparse(sample.X_log) else sample.X_log
    np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(sample.barcodes, np.array(["spot_a", "spot_b", "spot_c"]))
    np.testing.assert_array_equal(sample.gene_names, np.array(["GENE_A", "GENE_B", "GENE_C"]))
    np.testing.assert_allclose(sample.coords, adata.obsm["spatial"])


def test_load_sample_data_can_skip_expression_preprocessing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    values = sp.csr_matrix(np.array([[0.0, 1.5], [2.0, 0.0]], dtype=float))
    adata = ad.AnnData(
        X=values,
        obs=pd.DataFrame(index=["spot_a", "spot_b"]),
        var=pd.DataFrame(index=["GENE_A", "GENE_B"]),
    )
    adata.obsm["spatial"] = np.array([[0.0, 0.0], [1.0, 1.0]])
    path = tmp_path / "preprocessed_loader_test.h5ad"
    adata.write_h5ad(path)

    class FakeScanpy:
        normalize_called = False
        log_called = False

        @staticmethod
        def read_h5ad(path: Path):
            return ad.read_h5ad(path)

        class pp:
            @staticmethod
            def normalize_total(*args, **kwargs) -> None:
                FakeScanpy.normalize_called = True

            @staticmethod
            def log1p(*args, **kwargs) -> None:
                FakeScanpy.log_called = True

    monkeypatch.setattr(io_utils, "_import_scanpy", lambda: FakeScanpy)
    sample = io_utils.load_sample_data(
        InputConfig(
            adata=path,
            spatial_key="spatial",
            expression_layer=None,
            gene_name_column=None,
            normalize_expression=False,
            image_features=ImageFeatureConfig(enabled=False),
        )
    )

    observed = sample.X_log.toarray() if sp.issparse(sample.X_log) else sample.X_log
    np.testing.assert_allclose(observed, values.toarray())
    assert not FakeScanpy.normalize_called
    assert not FakeScanpy.log_called
