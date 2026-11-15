from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import NullModelConfig
from .io_utils import SampleData


def compute_gene_matching_stats(
    sample: SampleData,
    spatial_graph: sp.csr_matrix,
    cfg: NullModelConfig,
    fused_graph: sp.csr_matrix | None = None,
) -> pd.DataFrame:
    X = sample.X_log
    requested = set(cfg.match_on) | set(cfg.extra_var_columns)
    need_variance = "variance" in requested
    need_spatial_moran = bool({"moran_i", "moran_i_spatial"} & requested)
    need_spatial_laplacian = bool({"laplacian_energy", "laplacian_energy_spatial"} & requested)
    need_fused_moran = "moran_i_fused" in requested
    need_fused_laplacian = "laplacian_energy_fused" in requested

    if sp.issparse(X):
        mean_expr = np.asarray(X.mean(axis=0)).ravel()
        det_rate = np.asarray((X > 0).mean(axis=0)).ravel()
        if need_variance:
            mean_sq = np.asarray(X.multiply(X).mean(axis=0)).ravel()
            variance = np.maximum(mean_sq - mean_expr ** 2, 0.0)
    else:
        mean_expr = np.asarray(X.mean(axis=0)).ravel()
        det_rate = np.asarray((X > 0).mean(axis=0)).ravel()
        if need_variance:
            variance = np.asarray(X.var(axis=0)).ravel()

    data = {
        "gene": sample.gene_names.astype(str),
        "gene_upper": np.char.upper(sample.gene_names.astype(str)),
        "mean_expr": mean_expr,
        "log_mean_expr": np.log1p(mean_expr),
        "det_rate": det_rate,
    }
    if need_variance:
        data["variance"] = variance

    need_any_spatial = need_spatial_moran or need_spatial_laplacian
    spatial_moran = spatial_laplacian = None
    if need_any_spatial:
        spatial_moran, spatial_laplacian = _compute_graph_stats_per_gene(
            X,
            spatial_graph,
            compute_moran=need_spatial_moran,
            compute_laplacian=need_spatial_laplacian,
        )
    if need_spatial_moran:
        data["moran_i"] = spatial_moran
        data["moran_i_spatial"] = spatial_moran
    if need_spatial_laplacian:
        data["laplacian_energy"] = spatial_laplacian
        data["laplacian_energy_spatial"] = spatial_laplacian

    if need_fused_moran or need_fused_laplacian:
        if fused_graph is None:
            fused_moran, fused_laplacian = _compute_graph_stats_per_gene(
                X,
                spatial_graph,
                compute_moran=need_fused_moran,
                compute_laplacian=need_fused_laplacian,
            )
        else:
            fused_moran, fused_laplacian = _compute_graph_stats_per_gene(
                X,
                fused_graph,
                compute_moran=need_fused_moran,
                compute_laplacian=need_fused_laplacian,
            )
        if need_fused_moran:
            data["moran_i_fused"] = fused_moran
        if need_fused_laplacian:
            data["laplacian_energy_fused"] = fused_laplacian

    df = pd.DataFrame(data)
    for column in cfg.extra_var_columns:
        if column in sample.adata.var.columns:
            vals = pd.to_numeric(sample.adata.var[column], errors="coerce").to_numpy()
            df[column] = vals
    return df


def _compute_morans_i_per_gene(X, spatial_graph: sp.csr_matrix) -> np.ndarray:
    moran, _ = _compute_graph_stats_per_gene(
        X, spatial_graph, compute_moran=True, compute_laplacian=False
    )
    assert moran is not None
    return moran


def _compute_laplacian_energy_per_gene(X, graph: sp.csr_matrix) -> np.ndarray:
    _, energy = _compute_graph_stats_per_gene(
        X, graph, compute_moran=False, compute_laplacian=True
    )
    assert energy is not None
    return energy


def _compute_graph_stats_per_gene(
    X,
    graph: sp.csr_matrix,
    *,
    compute_moran: bool,
    compute_laplacian: bool,
    chunk_size: int = 256,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute graph statistics without materializing a full ``W @ X`` matrix."""
    W = graph.copy().tocsr()
    W.setdiag(0.0)
    W.eliminate_zeros()
    n = W.shape[0]
    if n == 0 or W.nnz == 0:
        zeros = np.zeros(X.shape[1], dtype=float)
        return (zeros.copy() if compute_moran else None, zeros if compute_laplacian else None)
    deg = np.asarray(W.sum(axis=1)).ravel()
    s0 = float(deg.sum())
    if s0 <= 0:
        zeros = np.zeros(X.shape[1], dtype=float)
        return (zeros.copy() if compute_moran else None, zeros if compute_laplacian else None)

    n_genes = int(X.shape[1])
    moran = np.zeros(n_genes, dtype=float) if compute_moran else None
    energy = np.zeros(n_genes, dtype=float) if compute_laplacian else None
    for start in range(0, n_genes, int(chunk_size)):
        stop = min(n_genes, start + int(chunk_size))
        block = X[:, start:stop]
        if sp.issparse(block):
            block = block.tocsr()
            x_sum = np.asarray(block.sum(axis=0)).ravel()
            square = block.multiply(block)
            x_sq_sum = np.asarray(square.sum(axis=0)).ravel()
            wx = W @ block
            xtwx = np.asarray(block.multiply(wx).sum(axis=0)).ravel()
            dtx = np.asarray(deg.reshape(1, -1) @ block).ravel()
            dtx2 = np.asarray(deg.reshape(1, -1) @ square).ravel()
        else:
            block = np.asarray(block, dtype=float)
            x_sum = block.sum(axis=0)
            x_sq_sum = np.square(block).sum(axis=0)
            wx = W @ block
            xtwx = np.sum(block * wx, axis=0)
            dtx = deg @ block
            dtx2 = deg @ np.square(block)
        mu = x_sum / float(n)
        centered_xtwx = xtwx - 2.0 * mu * dtx + (mu**2) * s0
        denominator = np.maximum(x_sq_sum - float(n) * (mu**2), 1e-12)
        if compute_moran:
            assert moran is not None
            moran[start:stop] = (float(n) / s0) * (centered_xtwx / denominator)
        if compute_laplacian:
            assert energy is not None
            centered_dtx2 = dtx2 - 2.0 * mu * dtx + (mu**2) * s0
            energy[start:stop] = np.maximum(centered_dtx2 - centered_xtwx, 0.0) / denominator
    if moran is not None:
        moran[~np.isfinite(moran)] = 0.0
    if energy is not None:
        energy[~np.isfinite(energy)] = 0.0
    return moran, energy
