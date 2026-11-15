from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import InputConfig


@dataclass
class SampleData:
    adata: Any
    X_log: sp.spmatrix | np.ndarray
    coords: np.ndarray
    barcodes: np.ndarray
    gene_names: np.ndarray
    image_features: Optional[np.ndarray] = None
    expression_embedding: Optional[np.ndarray] = None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_dataframe(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def load_sample_data(cfg: InputConfig) -> SampleData:
    sc = _import_scanpy()
    adata = sc.read_h5ad(cfg.adata)
    ids = adata.obs_names.astype(str)
    if not ids.is_unique or (ids.str.strip() == "").any():
        raise ValueError("Observation identifiers must be unique and nonempty.")
    if cfg.spatial_key not in adata.obsm:
        raise KeyError(f"Spatial key {cfg.spatial_key!r} not found in adata.obsm.")
    coords = np.asarray(adata.obsm[cfg.spatial_key], dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"adata.obsm[{cfg.spatial_key!r}] must have shape (n_spots, >=2).")
    if not np.isfinite(coords).all():
        raise ValueError("Spatial coordinates must be finite.")

    expression_layer = str(cfg.expression_layer) if cfg.expression_layer is not None else None
    use_raw = expression_layer is not None and expression_layer.lower() in {"raw", ".raw", "adata.raw"}
    if use_raw:
        if adata.raw is None:
            raise KeyError("inputs.expression_layer requested raw, but adata.raw is not present.")
    elif expression_layer is not None and expression_layer not in adata.layers:
        raise KeyError(
            f"Expression layer {cfg.expression_layer!r} not found in adata.layers."
        )
    if use_raw:
        work = adata.raw.to_adata().copy()
        work.obs = adata.obs.copy()
        for key in adata.obsm.keys():
            work.obsm[key] = np.asarray(adata.obsm[key]).copy()
    else:
        expr = adata.layers[expression_layer] if expression_layer else adata.X
        work = adata.copy()
        if expression_layer:
            work.X = expr.copy()
    values = work.X.data if sp.issparse(work.X) else np.asarray(work.X)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expression must be finite and nonnegative; use counts or unscaled log-normalized expression.")
    if cfg.normalize_expression:
        sc.pp.normalize_total(work, target_sum=1e4, inplace=True)
        sc.pp.log1p(work)
    gene_names = _resolve_gene_names(work, cfg)
    canonical = pd.Index(np.char.upper(gene_names.astype(str)))
    if not canonical.is_unique or (canonical.str.strip() == "").any():
        raise ValueError("Gene identifiers must be unique after uppercasing. Resolve duplicated gene symbols before analysis.")

    image_features = _load_image_features(work, cfg)
    return SampleData(
        adata=work,
        X_log=work.X,
        coords=coords,
        barcodes=work.obs_names.astype(str).to_numpy(),
        gene_names=gene_names,
        image_features=image_features,
        expression_embedding=None,
    )


def _resolve_gene_names(adata, cfg: InputConfig) -> np.ndarray:
    if cfg.gene_name_column is None:
        return adata.var_names.astype(str).to_numpy()
    column = str(cfg.gene_name_column)
    if column not in adata.var.columns:
        raise KeyError(
            f"Gene name column {column!r} not found in adata.var. "
            f"Available var columns: {list(adata.var.columns)}"
        )
    names = adata.var[column].astype(str).to_numpy()
    missing = pd.isna(adata.var[column]).to_numpy() | (pd.Series(names).str.len().to_numpy() == 0)
    if np.any(missing):
        fallback = adata.var_names.astype(str).to_numpy()
        names = names.copy()
        names[missing] = fallback[missing]
    return names.astype(str)


def _load_image_features(adata, cfg: InputConfig) -> Optional[np.ndarray]:
    img_cfg = cfg.image_features
    if not img_cfg.enabled:
        return None
    if img_cfg.obsm_key is not None:
        if img_cfg.obsm_key not in adata.obsm:
            raise KeyError(f"Image feature key {img_cfg.obsm_key!r} not found in adata.obsm.")
        arr = np.asarray(adata.obsm[img_cfg.obsm_key], dtype=float)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Image features must be a finite two-dimensional matrix.")
        if arr.shape[0] != adata.n_obs:
            raise ValueError(
                f"Image feature matrix row count {arr.shape[0]} does not match n_obs={adata.n_obs}."
            )
        return arr
    assert img_cfg.csv_path is not None
    df = pd.read_csv(img_cfg.csv_path)
    if img_cfg.barcode_column not in df.columns:
        raise KeyError(
            f"Image feature CSV missing barcode column {img_cfg.barcode_column!r}: {img_cfg.csv_path}"
        )
    feat_cols = [c for c in df.columns if c != img_cfg.barcode_column]
    if not feat_cols:
        raise ValueError(f"No feature columns found in image feature CSV: {img_cfg.csv_path}")
    indexed = df.set_index(img_cfg.barcode_column)
    if not indexed.index.is_unique:
        raise ValueError("Image feature CSV contains duplicated observation identifiers.")
    aligned = indexed.reindex(adata.obs_names.astype(str))
    if aligned.isnull().any(axis=None):
        missing = int(aligned.isnull().any(axis=1).sum())
        raise ValueError(
            f"Image feature CSV could not be aligned to all spots; missing rows for {missing} spots."
        )
    return aligned[feat_cols].to_numpy(dtype=float)


def compute_gene_stats(X_log: sp.spmatrix | np.ndarray) -> pd.DataFrame:
    if sp.issparse(X_log):
        mean_expr = np.asarray(X_log.mean(axis=0)).ravel()
        det_rate = np.asarray((X_log > 0).mean(axis=0)).ravel()
    else:
        mean_expr = np.asarray(X_log.mean(axis=0)).ravel()
        det_rate = np.asarray((X_log > 0).mean(axis=0)).ravel()
    return pd.DataFrame(
        {
            "mean_expr": mean_expr,
            "log_mean_expr": np.log1p(mean_expr),
            "det_rate": det_rate,
        }
    )


def take_dense_columns(X: sp.spmatrix | np.ndarray, idx: np.ndarray) -> np.ndarray:
    if idx.size == 0:
        return np.zeros((X.shape[0], 0), dtype=float)
    if sp.issparse(X):
        return np.asarray(X[:, idx].toarray(), dtype=float)
    return np.asarray(X[:, idx], dtype=float)


def snapshot_config_text(config_text: str, out_path: Path) -> None:
    out_path.write_text(config_text, encoding="utf-8")


def _import_scanpy():
    os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "gwascape-numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gwascape-mpl"))
    os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "gwascape-cache"))
    for key in ("NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"):
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
    import scanpy as sc

    return sc
