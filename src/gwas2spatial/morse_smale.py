"""
Graph-based Morse–Smale niche decomposition for multi-scale trait maps.

This module implements an end-to-end pipeline that:
1. Applies deterministic tie-breaking and optional mild denoising.
2. Detects robust peaks via local maxima and prominence filtering.
3. Enforces optional peak spacing on the graph.
4. Runs discrete steepest-ascent flow to assign basins.
5. Extracts boundaries, ridge heights, and basin adjacency.
6. Summarises per-scale geometry and cross-scale stability.
7. Provides hooks for spatially aware null models (permutation, spectral sign flip).

Dependencies: numpy, scipy (sparse + sparse.linalg).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components


ArrayLike = np.ndarray


@dataclass
class BasinSummary:
    mean: float
    mass: float
    size: int
    core_mean: Optional[float] = None
    core_size: Optional[int] = None


@dataclass
class ScaleResult:
    peaks: np.ndarray
    prominence: np.ndarray
    assignments: np.ndarray  # basin label for each node (peak id)
    basins: Dict[int, np.ndarray]
    boundary_edges: np.ndarray  # shape (E_b, 2)
    boundary_nodes: np.ndarray
    stats: Dict[str, float]
    ridge_heights: np.ndarray
    basin_summaries: Dict[int, BasinSummary]
    ridge_heights_smoothed: Optional[np.ndarray] = None


def _neighbor_indices(csr: sp.csr_matrix, i: int) -> np.ndarray:
    return csr.indices[csr.indptr[i] : csr.indptr[i + 1]]


def neighbor_max(values: ArrayLike, csr: sp.csr_matrix, idxs: Optional[np.ndarray] = None) -> np.ndarray:
    """Return the maximum neighbor value for each node (or subset).

    Full-graph path (idxs=None) is fully vectorized via np.maximum.at.
    Subset path (idxs=peaks array) uses a dict-indexed loop over CSR edges,
    which is fast because the number of peaks is typically small.
    """
    if idxs is None:
        n = csr.shape[0]
        out = np.full(n, -np.inf, dtype=float)
        rows, cols = csr.nonzero()
        np.maximum.at(out, rows, values[cols])
        return out
    else:
        idxs = np.asarray(idxs, dtype=int)
        out = np.full(len(idxs), -np.inf, dtype=float)
        idx_pos = {int(p): t for t, p in enumerate(idxs)}
        rows, cols = csr.nonzero()
        for r, c in zip(rows.tolist(), cols.tolist()):
            t = idx_pos.get(r)
            if t is not None and values[c] > out[t]:
                out[t] = values[c]
        return out


def build_random_walk(adjacency: sp.csr_matrix, add_self_loops: bool = True) -> sp.csr_matrix:
    """Row-normalized random-walk transition matrix."""
    if add_self_loops:
        adjacency = adjacency + sp.eye(adjacency.shape[0], format="csr")
    deg = np.asarray(adjacency.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0
    inv_deg = sp.diags(1.0 / deg)
    return inv_deg @ adjacency


def diffuse_signal(P: sp.csr_matrix, s0: ArrayLike, steps: int) -> ArrayLike:
    """Compute P^steps @ s0 using repeated matvec for stability."""
    out = s0.astype(float, copy=True)
    for _ in range(steps):
        out = P @ out
    return out


def tie_break_signal(s: ArrayLike, delta_factor: float = 1e-8, seed: int = 0) -> ArrayLike:
    """Apply deterministic infinitesimal perturbation."""
    rng = np.random.default_rng(seed)
    delta = delta_factor * np.std(s)
    return s + delta * rng.random(len(s))


def smooth_signal(s: ArrayLike, P: sp.csr_matrix, lam: float = 0.1) -> ArrayLike:
    """Weak smoothing to suppress micro-peaks."""
    if lam <= 0:
        return s
    return (1.0 - lam) * s + lam * (P @ s)


def find_local_maxima(values: ArrayLike, adjacency: sp.csr_matrix, strict: bool = True) -> np.ndarray:
    """Boolean mask of local maxima.

    If strict=True, require values[i] > max(neighbors). Otherwise allow plateau (>=).
    """
    nb_max = neighbor_max(values, adjacency)
    return values > nb_max if strict else values >= nb_max


def apply_prominence_filter(
    peaks: np.ndarray,
    values: ArrayLike,
    adjacency: sp.csr_matrix,
    quantile: float = 0.9,
    absolute: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Filter peaks by prominence threshold.
    Returns (kept_peaks, kept_prominences) so downstream spacing stays aligned.
    """
    prom = values[peaks] - neighbor_max(values, adjacency, idxs=peaks)
    if prom.size == 0:
        tau = np.inf
        return np.array([], dtype=int), np.array([], dtype=prom.dtype)
    tau = absolute if absolute is not None else np.quantile(prom, quantile)
    keep_mask = prom >= tau
    return peaks[keep_mask], prom[keep_mask]


def nodes_within_hops(adjacency: sp.csr_matrix, start: int, hops: int) -> np.ndarray:
    """BFS to collect nodes within <= hops from start."""
    visited = {start}
    frontier = {start}
    for _ in range(hops):
        new_frontier = set()
        for node in frontier:
            for nb in _neighbor_indices(adjacency, node):
                if nb not in visited:
                    visited.add(nb)
                    new_frontier.add(nb)
        if not new_frontier:
            break
        frontier = new_frontier
    return np.fromiter(visited, dtype=int)


def enforce_peak_spacing(
    peaks: np.ndarray,
    prominence: np.ndarray,
    adjacency: sp.csr_matrix,
    delta_hops: int,
) -> np.ndarray:
    """Greedy spacing: keep high-prominence peaks; discard others within delta hops."""
    order = np.argsort(prominence)[::-1]
    kept = []
    banned = set()
    for idx in order:
        p = int(peaks[idx])
        if p in banned:
            continue
        kept.append(p)
        for nbh in nodes_within_hops(adjacency, p, delta_hops):
            banned.add(int(nbh))
    return np.array(kept, dtype=int)


def steepest_ascent_map(values: ArrayLike, tie_values: ArrayLike, adjacency: sp.csr_matrix) -> np.ndarray:
    """Return next hop for steepest ascent with deterministic ties."""
    n = len(values)
    nxt = np.arange(n, dtype=int)
    for i in range(n):
        nb = _neighbor_indices(adjacency, i)
        if nb.size == 0:
            nxt[i] = i
            continue
        candidates = np.concatenate(([i], nb))
        best_idx = np.lexsort(
            (
                tie_values[candidates],
                values[candidates],
            )
        )[-1]
        nxt[i] = candidates[best_idx]
    return nxt


def attractors(flow: np.ndarray) -> np.ndarray:
    """Find terminal node of flow for each node using path compression."""
    n = len(flow)
    attr = np.full(n, -1, dtype=int)
    for i in range(n):
        path = []
        j = i
        while attr[j] == -1:
            path.append(j)
            nj = flow[j]
            if nj == j:
                attr[j] = j
                break
            j = nj
        label = attr[j]
        for node in path:
            attr[node] = label
    return attr


def reroute_to_kept(
    adjacency: sp.csr_matrix,
    kept_peaks: np.ndarray,
    base_labels: np.ndarray,
) -> np.ndarray:
    """
    Ensure every node is assigned to a kept peak.
    Nodes already pointing to a kept peak retain that assignment;
    others are assigned by multi-source BFS seeded at kept peaks.
    """
    n = adjacency.shape[0]
    labels = np.full(n, -1, dtype=int)
    kept_set = set(int(p) for p in kept_peaks)
    for i in range(n):
        if base_labels[i] in kept_set:
            labels[i] = int(base_labels[i])
    # Every node already flowing to a retained peak is a valid basin seed.
    # Queueing only the peak can strand unassigned nodes behind pre-labelled
    # nodes, because labelled nodes are not re-enqueued during expansion.
    q = deque(np.flatnonzero(labels != -1).astype(int).tolist())
    for p in kept_peaks:
        labels[int(p)] = int(p)
    while q:
        u = q.popleft()
        for v in _neighbor_indices(adjacency, u):
            if labels[v] == -1:
                labels[v] = labels[u]
                q.append(int(v))
    return labels


def basin_partition(labels: np.ndarray) -> Dict[int, np.ndarray]:
    """Group node indices by basin label."""
    basins: Dict[int, List[int]] = {}
    for i, lab in enumerate(labels):
        basins.setdefault(int(lab), []).append(i)
    return {k: np.array(v, dtype=int) for k, v in basins.items()}


def boundary_from_labels(adjacency: sp.csr_matrix, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return boundary edges (i,j) with differing labels and the boundary node set."""
    rows, cols = adjacency.nonzero()
    mask = labels[rows] != labels[cols]
    edges = np.stack((rows[mask], cols[mask]), axis=1)
    # remove duplicate pairs by enforcing i < j
    edges = edges[edges[:, 0] < edges[:, 1]]
    boundary_nodes = np.unique(edges.flatten()) if edges.size else np.array([], dtype=int)
    return edges, boundary_nodes


def ridge_heights(edges: np.ndarray, values: ArrayLike) -> np.ndarray:
    if edges.size == 0:
        return np.array([], dtype=float)
    return np.minimum(values[edges[:, 0]], values[edges[:, 1]])


def basin_summaries(
    basins: Dict[int, np.ndarray],
    raw_signal: ArrayLike,
    q_core: Optional[float] = 0.1,
) -> Dict[int, BasinSummary]:
    summaries: Dict[int, BasinSummary] = {}
    for peak, nodes in basins.items():
        vals = raw_signal[nodes]
        size = len(nodes)
        mean = float(vals.mean()) if size else 0.0
        mass = float(np.clip(vals, 0, None).sum())
        core_mean = None
        core_size = None
        if q_core is not None and size > 0:
            k = max(1, int(np.ceil(q_core * size)))
            top_vals = np.partition(vals, -k)[-k:]
            core_mean = float(top_vals.mean())
            core_size = k
        summaries[int(peak)] = BasinSummary(
            mean=mean,
            mass=mass,
            size=size,
            core_mean=core_mean,
            core_size=core_size,
        )
    return summaries


def compute_scale_stats(
    peaks: np.ndarray,
    basins: Dict[int, np.ndarray],
    boundary_nodes: np.ndarray,
    ridge_vals: np.ndarray,
    n_nodes: int,
) -> Dict[str, float]:
    if len(peaks) == 0:
        return {"K": 0, "D": 0.0, "B": 0.0, "H": 0.0, "no_peaks": True}
    dom = max(len(v) for v in basins.values()) / float(n_nodes)
    bfrac = len(boundary_nodes) / float(n_nodes)
    hmean = float(ridge_vals.mean()) if ridge_vals.size else 0.0
    return {"K": int(len(peaks)), "D": dom, "B": bfrac, "H": hmean, "no_peaks": False}


def iou_overlap(assign_a: np.ndarray, assign_b: np.ndarray) -> float:
    """Median IoU between matched basins of two partitions."""
    labels_a = np.unique(assign_a)
    labels_b = np.unique(assign_b)
    if labels_a.size == 0 or labels_b.size == 0:
        return 0.0
    ious = []
    for la in labels_a:
        mask_a = assign_a == la
        best = 0.0
        for lb in labels_b:
            mask_b = assign_b == lb
            inter = np.logical_and(mask_a, mask_b).sum()
            union = np.logical_or(mask_a, mask_b).sum()
            if union > 0:
                best = max(best, inter / union)
        ious.append(best)
    return float(np.median(ious)) if ious else 0.0


def boundary_jaccard(bound_a: np.ndarray, bound_b: np.ndarray) -> float:
    if bound_a.size == 0 and bound_b.size == 0:
        return 1.0
    inter = len(np.intersect1d(bound_a, bound_b))
    union = len(np.union1d(bound_a, bound_b))
    return float(inter / union) if union > 0 else 0.0


def spectral_sign_flip_null(signal: ArrayLike, laplacian: sp.csr_matrix, k: Optional[int] = None, seed: int = 0) -> ArrayLike:
    """
    Spatially conformal null: preserve power spectrum, randomize signs of eigen-coefficients.
    If k is provided, uses top-k eigenvectors; otherwise uses full dense eigendecomposition (small graphs only).
    """
    rng = np.random.default_rng(seed)
    n = laplacian.shape[0]
    mu = signal.mean()
    sig = signal - mu
    if k is None or k >= n:
        # small graph branch
        vals, vecs = np.linalg.eigh(laplacian.toarray())
    else:
        vals, vecs = spla.eigsh(laplacian, k=k, which="SM")
    coeffs = vecs.T @ sig
    flips = rng.choice([-1.0, 1.0], size=coeffs.shape)
    if flips.size > 0:
        flips[0] = 1.0  # keep DC / smallest-eig mode stable
    return vecs @ (flips * coeffs) + mu


def _ensure_peak_per_component(adjacency: sp.csr_matrix, values: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """
    Ensure each connected component has at least one peak.
    If a component lacks peaks, add its argmax(values).
    """
    n_components, comp = connected_components(adjacency, directed=False, return_labels=True)
    if n_components <= 1:
        return peaks
    peaks = np.asarray(peaks, dtype=int)
    peak_comp = set(comp[p] for p in peaks) if peaks.size else set()
    extra = []
    for c in range(n_components):
        if c in peak_comp:
            continue
        nodes = np.where(comp == c)[0]
        if nodes.size == 0:
            continue
        p = int(nodes[np.argmax(values[nodes])])
        extra.append(p)
    if extra:
        peaks = np.unique(np.concatenate([peaks, np.array(extra, dtype=int)]))
    return peaks


class MorseSmaleDecomposer:
    """
    Orchestrates the Morse–Smale niche decomposition across multiple scales.
    """

    def __init__(
        self,
        adjacency: sp.csr_matrix,
        random_walk: Optional[sp.csr_matrix] = None,
    ):
        # Strict local maxima are undefined when every node is its own neighbor.
        # Topology also requires an undirected neighborhood so multi-source basin
        # routing can reach every node in a connected component.
        topology_adjacency = adjacency.tocsr().copy()
        topology_adjacency.setdiag(0.0)
        topology_adjacency.eliminate_zeros()
        self.adjacency = topology_adjacency.maximum(topology_adjacency.T).tocsr()
        self.P = random_walk if random_walk is not None else build_random_walk(self.adjacency)
        self.n = self.adjacency.shape[0]

    def run_scale(
        self,
        signal: ArrayLike,
        lam: float = 0.1,
        tie_seed: int = 0,
        prominence_quantile: float = 0.9,
        prominence_absolute: Optional[float] = None,
        spacing_hops: Optional[int] = None,
        core_q: float = 0.1,
    ) -> ScaleResult:
        """Run the pipeline for a single scale."""
        tilde = tie_break_signal(signal, seed=tie_seed)
        smoothed = smooth_signal(tilde, self.P, lam=lam)

        peak_mask = find_local_maxima(smoothed, self.adjacency, strict=True)
        peaks = np.where(peak_mask)[0]
        peaks, prom = apply_prominence_filter(
            peaks, smoothed, self.adjacency, quantile=prominence_quantile, absolute=prominence_absolute
        )

        if peaks.size == 0:
            # fallback: take global maximum as a single peak
            p = int(np.argmax(smoothed))
            peaks = np.array([p], dtype=int)
            prom = np.array([np.inf], dtype=float)

        if spacing_hops is not None and spacing_hops > 0 and len(peaks) > 0:
            peaks = enforce_peak_spacing(peaks, prom, self.adjacency, spacing_hops)

        peaks = _ensure_peak_per_component(self.adjacency, smoothed, peaks)
        # Spacing and component completion can change peak membership. Recompute
        # local prominence so each retained peak has the correct aligned value.
        prom = smoothed[peaks] - neighbor_max(smoothed, self.adjacency, idxs=peaks)

        flow = steepest_ascent_map(smoothed, tilde, self.adjacency)
        attract = attractors(flow)
        labels = reroute_to_kept(self.adjacency, peaks, attract)
        if (labels == -1).any():
            labels[labels == -1] = attract[labels == -1]
        basins = basin_partition(labels)

        boundary_edges, boundary_nodes = boundary_from_labels(self.adjacency, labels)
        ridges_sm = ridge_heights(boundary_edges, smoothed)
        ridges_raw = ridge_heights(boundary_edges, signal)
        stats = compute_scale_stats(peaks, basins, boundary_nodes, ridges_raw, self.n)
        summaries = basin_summaries(basins, signal, q_core=core_q)

        return ScaleResult(
            peaks=peaks,
            prominence=prom,
            assignments=labels,
            basins=basins,
            boundary_edges=boundary_edges,
            boundary_nodes=boundary_nodes,
            ridge_heights=ridges_raw,
            ridge_heights_smoothed=ridges_sm,
            stats=stats,
            basin_summaries=summaries,
        )

    def run_multi_scale(
        self,
        signals: Dict[int, ArrayLike],
        lam: float = 0.1,
        tie_seed: int = 0,
        prominence_quantile: float = 0.9,
        prominence_absolute: Optional[float] = None,
        spacing_hops: Optional[int] = None,
        core_q: float = 0.1,
    ) -> Tuple[Dict[int, ScaleResult], Dict[Tuple[int, int], Dict[str, float]]]:
        """
        Run all scales and compute pairwise stability metrics for neighboring scales.
        Returns (results_by_scale, stability_dict).
        """
        scales = sorted(signals.keys())
        results: Dict[int, ScaleResult] = {}
        for m in scales:
            results[m] = self.run_scale(
                signals[m],
                lam=lam,
                tie_seed=tie_seed,
                prominence_quantile=prominence_quantile,
                prominence_absolute=prominence_absolute,
                spacing_hops=spacing_hops,
                core_q=core_q,
            )

        stability: Dict[Tuple[int, int], Dict[str, float]] = {}
        for a, b in zip(scales[:-1], scales[1:]):
            iou = iou_overlap(results[a].assignments, results[b].assignments)
            jacc = boundary_jaccard(results[a].boundary_nodes, results[b].boundary_nodes)
            stability[(a, b)] = {"IoU": iou, "Jaccard_boundary": jacc}
        return results, stability


__all__ = [
    "MorseSmaleDecomposer",
    "ScaleResult",
    "BasinSummary",
    "build_random_walk",
    "diffuse_signal",
    "spectral_sign_flip_null",
]
