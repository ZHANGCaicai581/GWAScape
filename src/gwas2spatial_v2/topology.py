from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp

from gwas2spatial import MorseSmaleDecomposer

from .config import TopologyConfig
from .field import TraitFieldResult


@dataclass
class TopologyResult:
    assignments_by_scale: Dict[int, np.ndarray]
    boundary_nodes_by_scale: Dict[int, np.ndarray]
    boundary_edges_by_scale: Dict[int, np.ndarray]
    peak_prominence_by_scale: Dict[int, Dict[int, float]]
    peak_signal_by_scale: Dict[int, Dict[int, float]]
    peak_table: pd.DataFrame
    stats_table: pd.DataFrame
    stability_table: pd.DataFrame


def run_topology(
    fields: TraitFieldResult,
    adjacency: sp.csr_matrix,
    random_walk: sp.csr_matrix,
    cfg: TopologyConfig,
) -> TopologyResult:
    signals = {
        scale: _select_topology_signal(res, cfg.signal_for_topology)
        for scale, res in fields.scale_results.items()
    }
    ms = MorseSmaleDecomposer(adjacency, random_walk=random_walk)
    results, stability = ms.run_multi_scale(
        signals,
        lam=cfg.lam,
        tie_seed=cfg.tie_seed,
        prominence_quantile=cfg.prominence_quantile,
        prominence_absolute=cfg.prominence_absolute,
        spacing_hops=cfg.spacing_hops,
        core_q=cfg.core_q,
    )

    peak_rows = []
    stat_rows = []
    assignments = {}
    boundaries = {}
    boundary_edges = {}
    peak_prominence_by_scale = {}
    peak_signal_by_scale = {}
    for scale, res in results.items():
        scale_int = int(scale)
        assignment = np.asarray(res.assignments, dtype=int)
        assignments[scale_int] = assignment
        edges = _boundary_edges_from_assignments(adjacency, assignment)
        boundary_edges[scale_int] = edges
        boundaries[scale_int] = np.unique(edges.ravel()) if edges.size else np.array([], dtype=int)
        peak_prominence_by_scale[int(scale)] = {}
        peak_signal_by_scale[int(scale)] = {}
        signal = signals[int(scale)]
        for i, peak in enumerate(res.peaks):
            prominence = float(res.prominence[i]) if i < len(res.prominence) else np.nan
            peak_value = float(signal[int(peak)])
            peak_prominence_by_scale[int(scale)][int(peak)] = prominence
            peak_signal_by_scale[int(scale)][int(peak)] = peak_value
            peak_rows.append(
                {
                    "scale": int(scale),
                    "peak_node": int(peak),
                    "peak_signal": peak_value,
                    "peak_prominence": prominence,
                }
            )
        row = {"scale": int(scale)}
        row.update(res.stats)
        finite_prom = np.asarray(res.prominence[np.isfinite(res.prominence)], dtype=float)
        row["median_peak_prominence"] = float(np.median(finite_prom)) if finite_prom.size else np.nan
        row["max_peak_prominence"] = float(np.max(finite_prom)) if finite_prom.size else np.nan
        stat_rows.append(row)

    stability_rows = []
    for (left, right), metrics in stability.items():
        row = {"scale_left": int(left), "scale_right": int(right)}
        row.update(metrics)
        stability_rows.append(row)

    return TopologyResult(
        assignments_by_scale=assignments,
        boundary_nodes_by_scale=boundaries,
        boundary_edges_by_scale=boundary_edges,
        peak_prominence_by_scale=peak_prominence_by_scale,
        peak_signal_by_scale=peak_signal_by_scale,
        peak_table=pd.DataFrame(peak_rows),
        stats_table=pd.DataFrame(stat_rows),
        stability_table=pd.DataFrame(stability_rows),
    )


def _select_topology_signal(res, signal_name: str) -> np.ndarray:
    if signal_name == "observed":
        return np.asarray(res.observed, dtype=float)
    if signal_name == "contrast":
        return np.asarray(res.observed - res.null_mean, dtype=float)
    if signal_name == "z_value":
        return np.asarray(res.z_value, dtype=float)
    raise ValueError(
        "signal_for_topology must be one of: observed, contrast, z_value."
    )


def _boundary_edges_from_assignments(
    adjacency: sp.spmatrix,
    assignments: np.ndarray,
) -> np.ndarray:
    """Return unique undirected graph edges crossing topology basin labels."""
    graph = adjacency.tocsr()
    labels = np.asarray(assignments)
    n_nodes = graph.shape[0]
    if graph.shape[0] != graph.shape[1]:
        raise ValueError("Topology adjacency must be square.")
    if labels.shape[0] != n_nodes:
        raise ValueError(
            f"Topology assignment length {labels.shape[0]} does not match graph size {n_nodes}."
        )
    rows, cols = graph.nonzero()
    mask = (rows < cols) & (labels[rows] != labels[cols])
    if not np.any(mask):
        return np.empty((0, 2), dtype=int)
    edges = np.column_stack((rows[mask], cols[mask])).astype(int, copy=False)
    return edges
