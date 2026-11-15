"""Deterministic tutorial data with no downloads or study-derived measurements."""
from pathlib import Path


def make_demo(output):
    import anndata as ad
    import numpy as np
    import pandas as pd
    import scipy.sparse as sp
    import yaml

    destination = Path(output).expanduser().resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Demo directory is not empty: {destination}. Choose a new --output.")
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    side, n_genes = 12, 240
    xx, yy = np.meshgrid(np.arange(side), np.arange(side))
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    rates = np.broadcast_to(rng.uniform(0.3, 3, n_genes), (side * side, n_genes)).copy()
    bump = np.exp(-((coords - [4, 5]) ** 2).sum(axis=1) / 8)
    rates[:, :16] += 3 * bump[:, None]
    genes = [f"GENE_{i:03d}" for i in range(n_genes)]
    obs = pd.DataFrame({"annotation": np.where(coords[:, 0] < 6, "left", "right")},
                       index=[f"spot_{i:03d}" for i in range(len(coords))])
    data = ad.AnnData(sp.csr_matrix(rng.poisson(rates).astype(np.float32)),
                     obs=obs, var=pd.DataFrame(index=genes))
    data.obsm["spatial"] = coords
    data.write_h5ad(destination / "toy.h5ad")
    pd.DataFrame({"SYMBOL": genes[:16], "ZSTAT": np.linspace(5, 2, 16),
                  "P": np.geomspace(1e-8, 1e-3, 16)}).to_csv(destination / "trait.csv", index=False)
    cfg = {
        "pipeline": {"sample_name": "toy", "output_dir": str(destination / "results"), "random_seed": 42},
        "inputs": {"adata": str(destination / "toy.h5ad"), "spatial_key": "spatial", "normalize_expression": True},
        "traits": [{"name": "TOY", "magma_csv": str(destination / "trait.csv"),
                    "gene_col": "SYMBOL", "score_col": "ZSTAT", "p_col": "P",
                    "unsigned_weight_mode": "neg_log10_p", "top_n": 16, "min_overlap": 10}],
        "graph": {"expression_hvg": 180, "expression_pca_dim": 10,
                  "min_expression_genes_after_exclusion": 50,
                  "weights": {"spatial": 0.5, "expression": 0.5, "image": 0.0}},
        "null_model": {"n_samples": 99, "seed": 42, "feature_match_k": 30, "n_bins": 5},
        "field": {"scales": [0, 1, 2, 4], "use_unsigned_scores": True,
                  "use_signed_scores": False, "positive_clip": False, "loo_null_standardization": True},
        "regions": {"annotation_columns": ["annotation"], "min_region_size": 10,
                    "basin_inference_mode": "exploratory", "cross_scale_region_correction": True},
        "topology": {"enabled": True},
        "cross_trait": {"enabled": False},
        "attribution": {"enabled": True},
    }
    path = destination / "toy.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path
