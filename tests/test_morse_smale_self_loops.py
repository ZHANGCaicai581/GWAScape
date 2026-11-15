from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from gwas2spatial.morse_smale import MorseSmaleDecomposer, reroute_to_kept  # noqa: E402


def test_self_loops_do_not_destroy_peaks_or_create_unretained_basins():
    # Two hills joined by a low bridge; the input deliberately includes the
    # same self-loops used by the production fused graph.
    rows = np.array([0, 1, 1, 2, 2, 3, 3, 4])
    cols = np.array([1, 0, 2, 1, 3, 2, 4, 3])
    graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(5, 5)).tocsr()
    graph = graph + sp.eye(5, format="csr")
    signal = np.array([3.0, 1.0, 0.0, 1.0, 2.5])

    result = MorseSmaleDecomposer(graph).run_scale(
        signal,
        lam=0.0,
        prominence_quantile=0.0,
        spacing_hops=0,
    )

    assert set(result.peaks) == {0, 4}
    assert set(np.unique(result.assignments)) == set(result.peaks)
    assert int(result.stats["K"]) == len(result.basins) == 2
    assert np.isfinite(result.prominence).all()


def test_reroute_expands_through_nodes_already_assigned_to_kept_peak():
    rows = np.array([0, 1, 1, 2, 2, 3])
    cols = np.array([1, 0, 2, 1, 3, 2])
    graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(4, 4)).tocsr()
    # Nodes 0 and 1 already flow to retained peak 0. Nodes 2 and 3 flow to an
    # unretained attractor and must be reached through pre-labelled node 1.
    labels = reroute_to_kept(graph, np.array([0]), np.array([0, 0, 3, 3]))
    np.testing.assert_array_equal(labels, np.zeros(4, dtype=int))
