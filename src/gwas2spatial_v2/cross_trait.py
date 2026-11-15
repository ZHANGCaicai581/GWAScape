from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, TruncatedSVD

from .config import CrossTraitConfig


@dataclass
class CrossTraitResult:
    matrix: pd.DataFrame
    trait_components: pd.DataFrame
    region_loadings: pd.DataFrame
    metadata: Dict[str, object]


def run_cross_trait_decomposition(
    region_tables: List[pd.DataFrame],
    cfg: CrossTraitConfig,
) -> CrossTraitResult | None:
    tables = [df for df in region_tables if df is not None and not df.empty]
    if not tables:
        return None
    full = pd.concat(tables, axis=0, ignore_index=True)
    full = full[full["region_type"].isin(cfg.region_types)].copy()
    if full.empty:
        return None
    full = _apply_annotation_scale_policy(full, cfg)
    if full.empty:
        return None
    if cfg.matrix_value not in full.columns:
        raise KeyError(
            f"Cross-trait matrix_value {cfg.matrix_value!r} not found in region table. "
            f"Available columns: {list(full.columns)}"
        )

    full["cross_trait_key"] = full.apply(lambda row: _cross_trait_key(row, cfg), axis=1)
    matrix = (
        full.pivot_table(
            index="trait",
            columns="cross_trait_key",
            values=cfg.matrix_value,
            aggfunc="mean",
            fill_value=0.0,
        )
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    if matrix.shape[0] < 2 or matrix.shape[1] < cfg.min_regions:
        return None

    max_components = min(matrix.shape[0], matrix.shape[1])
    n_components = max(1, min(int(cfg.n_components), max_components))
    X = matrix.to_numpy(dtype=float)
    if cfg.row_standardize:
        X = _row_standardize(X)
    matrix_used = pd.DataFrame(X, index=matrix.index, columns=matrix.columns)

    if cfg.method.lower() == "nmf":
        X_fit = np.maximum(X, 0.0)
        model = NMF(n_components=n_components, init="nndsvda", random_state=0, max_iter=1000)
        W = model.fit_transform(X_fit)
        H = model.components_
        explained = None
    else:
        model = TruncatedSVD(n_components=n_components, random_state=0)
        W = model.fit_transform(X)
        H = model.components_
        explained = model.explained_variance_ratio_.tolist()

    comp_names = [f"component_{i+1}" for i in range(n_components)]
    trait_components = pd.DataFrame(W, index=matrix.index, columns=comp_names).reset_index(names="trait")
    region_loadings = pd.DataFrame(H.T, index=matrix.columns, columns=comp_names).reset_index(names="cross_trait_key")
    metadata = {
        "method": cfg.method.lower(),
        "n_components": n_components,
        "n_traits": int(matrix.shape[0]),
        "n_regions": int(matrix.shape[1]),
        "matrix_value": cfg.matrix_value,
        "annotation_scale_policy": cfg.annotation_scale_policy,
        "predefined_scale": cfg.predefined_scale,
        "row_standardize": bool(cfg.row_standardize),
        "explained_variance_ratio": explained,
    }
    return CrossTraitResult(
        matrix=matrix_used.reset_index(),
        trait_components=trait_components,
        region_loadings=region_loadings,
        metadata=metadata,
    )


def _apply_annotation_scale_policy(full: pd.DataFrame, cfg: CrossTraitConfig) -> pd.DataFrame:
    ann = full["region_type"].astype(str).eq("annotation")
    if not ann.any():
        return full
    non_ann = full.loc[~ann].copy()
    ann_df = full.loc[ann].copy()
    policy = cfg.annotation_scale_policy
    if policy == "cross_scale":
        if "scale_label" in ann_df.columns:
            cross = ann_df["scale_label"].astype(str).eq("cross_scale")
        else:
            cross = pd.Series(False, index=ann_df.index)
        if not cross.any() and "scale" in ann_df.columns:
            scale_num = pd.to_numeric(ann_df["scale"], errors="coerce")
            cross = scale_num.eq(-1)
        if cross.any():
            ann_df = ann_df.loc[cross].copy()
    elif policy == "predefined":
        scale_num = pd.to_numeric(ann_df["scale"], errors="coerce")
        ann_df = ann_df.loc[scale_num.eq(int(cfg.predefined_scale))].copy()
    elif policy == "all":
        pass
    else:
        raise ValueError(
            "cross_trait.annotation_scale_policy must be one of: cross_scale, all, predefined."
        )
    return pd.concat([ann_df, non_ann], axis=0, ignore_index=True)


def _row_standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    return (X - mu) / (sd + 1e-12)


def _cross_trait_key(row: pd.Series, cfg: CrossTraitConfig) -> str:
    if str(row["region_type"]) == "annotation":
        if cfg.annotation_scale_policy == "all":
            return f"annotation::{row['region_group']}::{row['region_label']}::scale_{int(row['scale'])}"
        return f"annotation::{row['region_group']}::{row['region_label']}"
    return f"{row['trait']}::{row['region_key']}::view_{row['view']}"
