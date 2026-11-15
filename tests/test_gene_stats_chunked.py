from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from gwas2spatial_v2.gene_stats import _compute_graph_stats_per_gene


def test_chunked_graph_statistics_match_direct_formulas():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(17, 11))
    graph = sp.random(17, 17, density=0.2, random_state=4, format="csr")
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    moran_dense, energy_dense = _compute_graph_stats_per_gene(
        x, graph, compute_moran=True, compute_laplacian=True, chunk_size=3
    )
    moran_sparse, energy_sparse = _compute_graph_stats_per_gene(
        sp.csr_matrix(x), graph, compute_moran=True, compute_laplacian=True, chunk_size=4
    )
    np.testing.assert_allclose(moran_sparse, moran_dense, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(energy_sparse, energy_dense, rtol=1e-10, atol=1e-10)
