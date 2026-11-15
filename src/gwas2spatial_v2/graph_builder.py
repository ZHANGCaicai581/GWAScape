from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from gwas2spatial import build_random_walk

from .config import GraphConfig
from .io_utils import SampleData


@dataclass
class GraphBuildResult:
    adjacency: sp.csr_matrix
    random_walk: sp.csr_matrix
    expression_embedding: np.ndarray
    component_weights: Dict[str, float]
    component_stats: Dict[str, Dict[str, float]]
    expression_graph_metadata: Dict[str, float | int | bool]
    spatial_graph: sp.csr_matrix
    expression_graph: sp.csr_matrix
    image_graph: Optional[sp.csr_matrix]


def build_multiview_graph(
    sample: SampleData,
    cfg: GraphConfig,
    excluded_expression_genes: Optional[Set[str]] = None,
) -> GraphBuildResult:
    expr_embed, expr_meta = _compute_expression_embedding(
        sample,
        cfg,
        excluded_expression_genes=excluded_expression_genes,
    )
    sample.expression_embedding = expr_embed

    weights = cfg.weights.normalized()
    components: Dict[str, Optional[sp.csr_matrix]] = {
        "spatial": _build_knn_graph(
            sample.coords,
            k=cfg.spatial_k,
            length_scale=cfg.spatial_length_scale,
        ),
        "expression": _build_knn_graph(
            expr_embed,
            k=cfg.expression_k,
            length_scale=cfg.expression_length_scale,
        ),
        "image": None,
    }
    if sample.image_features is not None and weights["image"] > 0:
        components["image"] = _build_knn_graph(
            sample.image_features,
            k=cfg.image_k,
            length_scale=cfg.image_length_scale,
        )

    fused = sp.csr_matrix((sample.coords.shape[0], sample.coords.shape[0]), dtype=float)
    stats: Dict[str, Dict[str, float]] = {}
    for key, graph in components.items():
        if graph is None or weights[key] <= 0:
            continue
        fused = fused + weights[key] * graph
        stats[key] = _graph_stats(graph)
    if cfg.add_self_loops:
        fused = fused + sp.eye(fused.shape[0], format="csr")
    fused = fused.maximum(fused.T).tocsr()
    random_walk = build_random_walk(fused, add_self_loops=False)
    return GraphBuildResult(
        adjacency=fused,
        random_walk=random_walk,
        expression_embedding=expr_embed,
        component_weights=weights,
        component_stats=stats,
        expression_graph_metadata=expr_meta,
        spatial_graph=components["spatial"],
        expression_graph=components["expression"],
        image_graph=components["image"],
    )


def _compute_expression_embedding(
    sample: SampleData,
    cfg: GraphConfig,
    excluded_expression_genes: Optional[Set[str]] = None,
) -> Tuple[np.ndarray, Dict[str, float | int | bool]]:
    from .io_utils import _import_scanpy

    sc = _import_scanpy()
    work = sample.adata.copy()
    excluded = {g.upper() for g in (excluded_expression_genes or set())}
    n_excluded_available = 0
    exclusion_applied = False
    if cfg.exclude_trait_genes_from_expression and excluded:
        gene_upper = np.char.upper(np.asarray(sample.gene_names, dtype=str))
        keep_mask = ~np.isin(gene_upper, list(excluded))
        n_excluded_available = int((~keep_mask).sum())
        min_remaining = max(int(cfg.min_expression_genes_after_exclusion), int(cfg.expression_pca_dim) + 2)
        if int(keep_mask.sum()) >= min_remaining:
            work = work[:, keep_mask].copy()
            exclusion_applied = True

    n_hvg = min(int(cfg.expression_hvg), work.n_vars)
    n_pca = min(int(cfg.expression_pca_dim), max(2, work.n_obs - 1), n_hvg)
    if n_hvg < 2 or n_pca < 2:
        raise ValueError(
            "Too few genes remain to build the expression graph after trait-gene exclusion."
        )
    sc.pp.highly_variable_genes(work, n_top_genes=n_hvg, inplace=True)
    sc.tl.pca(work, n_comps=n_pca, use_highly_variable=True, svd_solver="arpack")
    metadata = {
        "exclude_trait_genes_from_expression": bool(cfg.exclude_trait_genes_from_expression),
        "exclusion_applied": bool(exclusion_applied),
        "n_excluded_trait_genes_available": int(n_excluded_available),
        "n_expression_genes_used": int(work.n_vars),
        "n_hvg": int(n_hvg),
        "n_pca": int(n_pca),
    }
    return np.asarray(work.obsm["X_pca"], dtype=float), metadata


def _build_knn_graph(features: np.ndarray, k: int, length_scale: float | None) -> sp.csr_matrix:
    k = max(2, min(int(k), features.shape[0]))
    nbrs = NearestNeighbors(n_neighbors=k).fit(features)
    dist, idx = nbrs.kneighbors(features)
    rows = np.repeat(np.arange(features.shape[0]), k)
    cols = idx.ravel()
    dist_flat = dist.ravel()
    sigma = float(length_scale) if length_scale is not None else np.median(dist_flat[dist_flat > 0])
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1.0
    data = np.exp(-((dist_flat ** 2) / (sigma ** 2 + 1e-12)))
    graph = sp.csr_matrix((data, (rows, cols)), shape=(features.shape[0], features.shape[0]))
    graph = graph.maximum(graph.T).tocsr()
    graph.setdiag(0.0)
    graph.eliminate_zeros()
    return graph


def _graph_stats(graph: sp.csr_matrix) -> Dict[str, float]:
    deg = np.asarray(graph.astype(bool).sum(axis=1)).ravel()
    return {
        "n_nodes": float(graph.shape[0]),
        "n_edges_undirected": float(graph.nnz / 2.0),
        "mean_degree": float(deg.mean()) if deg.size else 0.0,
        "max_degree": float(deg.max()) if deg.size else 0.0,
    }


def summarize_diffusion_scales(
    random_walk: sp.csr_matrix,
    coords: np.ndarray,
    scales: list[int],
) -> pd.DataFrame:
    scales_sorted = sorted({int(s) for s in scales})
    p = random_walk.tocsr()
    n_nodes = p.shape[0]
    n_seed = min(n_nodes, 512)
    seed_nodes = np.unique(np.linspace(0, n_nodes - 1, n_seed, dtype=int))
    current = sp.csr_matrix(
        (
            np.ones(seed_nodes.shape[0], dtype=float),
            (np.arange(seed_nodes.shape[0], dtype=int), seed_nodes),
        ),
        shape=(seed_nodes.shape[0], n_nodes),
    )
    current_scale = 0
    rows = []
    for scale in scales_sorted:
        while current_scale < scale:
            current = (current @ p).tocsr()
            current = _prune_transition_rows(current, max_entries_per_row=256, min_weight=1e-8)
            current.eliminate_zeros()
            current_scale += 1
        metrics = _transition_radius_metrics(current, coords, source_nodes=seed_nodes)
        metrics["scale"] = int(scale)
        metrics["n_source_nodes"] = int(seed_nodes.shape[0])
        metrics["scale_radius_estimation"] = "sampled_pruned_transition"
        rows.append(metrics)
    out = pd.DataFrame(rows)
    if not out.empty:
        cols = ["scale"] + [c for c in out.columns if c != "scale"]
        out = out[cols]
    return out


def _prune_transition_rows(
    transition: sp.csr_matrix,
    *,
    max_entries_per_row: int,
    min_weight: float,
) -> sp.csr_matrix:
    transition = transition.tocsr()
    rows = []
    cols = []
    data = []
    max_entries = max(1, int(max_entries_per_row))
    for row in range(transition.shape[0]):
        start, end = transition.indptr[row], transition.indptr[row + 1]
        row_cols = transition.indices[start:end]
        row_data = np.asarray(transition.data[start:end], dtype=float)
        keep = np.isfinite(row_data) & (row_data > float(min_weight))
        row_cols = row_cols[keep]
        row_data = row_data[keep]
        if row_data.size > max_entries:
            idx = np.argpartition(row_data, -max_entries)[-max_entries:]
            row_cols = row_cols[idx]
            row_data = row_data[idx]
        total = float(row_data.sum())
        if total > 0:
            row_data = row_data / total
        rows.extend([row] * row_cols.size)
        cols.extend(row_cols.tolist())
        data.extend(row_data.tolist())
    return sp.csr_matrix((data, (rows, cols)), shape=transition.shape)


def _transition_radius_metrics(
    transition: sp.csr_matrix,
    coords: np.ndarray,
    *,
    source_nodes: np.ndarray | None = None,
) -> Dict[str, float]:
    coords = np.asarray(coords[:, :2], dtype=float)
    if source_nodes is None:
        source_nodes = np.arange(transition.shape[0], dtype=int)
    source_nodes = np.asarray(source_nodes, dtype=int)
    if source_nodes.shape[0] != transition.shape[0]:
        raise ValueError("source_nodes length must match transition row count.")
    mean_radius = []
    q90_radius = []
    effective_n = []
    for i in range(transition.shape[0]):
        start, end = transition.indptr[i], transition.indptr[i + 1]
        cols = transition.indices[start:end]
        weights = np.asarray(transition.data[start:end], dtype=float)
        positive = np.isfinite(weights) & (weights > 0)
        cols = cols[positive]
        weights = weights[positive]
        if cols.size == 0:
            mean_radius.append(0.0)
            q90_radius.append(0.0)
            effective_n.append(0.0)
            continue
        weights = weights / (weights.sum() + 1e-12)
        source = int(source_nodes[i])
        dist = np.sqrt(np.sum((coords[cols] - coords[source]) ** 2, axis=1))
        mean_radius.append(float(np.sum(weights * dist)))
        effective_n.append(float(1.0 / (np.sum(weights ** 2) + 1e-12)))
        order = np.argsort(dist)
        cdf = np.cumsum(weights[order])
        q_idx = int(np.searchsorted(cdf, 0.9, side="left"))
        q_idx = min(q_idx, len(order) - 1)
        q90_radius.append(float(dist[order[q_idx]]))
    return {
        "median_mean_radius": float(np.median(mean_radius)),
        "median_q90_radius": float(np.median(q90_radius)),
        "median_effective_neighborhood": float(np.median(effective_n)),
        "mean_effective_neighborhood": float(np.mean(effective_n)),
        "transition_nnz": float(transition.nnz),
    }
