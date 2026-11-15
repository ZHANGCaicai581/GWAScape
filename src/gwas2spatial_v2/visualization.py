from __future__ import annotations

import argparse
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "gwascape-numba"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gwascape-mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "gwascape-cache"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D

from .config import PipelineConfig, load_config
from .io_utils import _import_scanpy, ensure_dir, save_json


@dataclass
class FigurePipelineConfig:
    result_root: Path
    output_dirname: str = "figures"
    traits: Optional[List[str]] = None
    views: Optional[List[str]] = None
    top_regions: int = 12
    top_genes: int = 15
    cross_trait_top_regions: int = 30
    soft_q_threshold: float = 0.10
    dpi: int = 300


@dataclass
class FigureContext:
    result_root: Path
    figure_root: Path
    cfg: PipelineConfig
    adata: Any
    coords: np.ndarray
    barcodes: np.ndarray


@dataclass
class TraitViewData:
    trait: str
    view: str
    view_root: Path
    fields_root: Path
    summary_scales: pd.DataFrame
    best_scale: pd.DataFrame
    scale_tables: Dict[int, pd.DataFrame]
    region_summary: pd.DataFrame
    topology_stats: pd.DataFrame
    topology_stability: pd.DataFrame
    topology_peaks: pd.DataFrame
    attribution: pd.DataFrame
    selected_scale: int


def run_figure_pipeline(
    result_root: str | Path,
    *,
    traits: Optional[Sequence[str]] = None,
    views: Optional[Sequence[str]] = None,
    output_dirname: str = "figures",
    top_regions: int = 12,
    top_genes: int = 15,
    cross_trait_top_regions: int = 30,
    soft_q_threshold: float = 0.10,
    dpi: int = 300,
) -> Path:
    fig_cfg = FigurePipelineConfig(
        result_root=Path(result_root).expanduser().resolve(),
        output_dirname=output_dirname,
        traits=_normalize_optional_list(traits),
        views=_normalize_optional_list(views),
        top_regions=int(top_regions),
        top_genes=int(top_genes),
        cross_trait_top_regions=int(cross_trait_top_regions),
        soft_q_threshold=float(soft_q_threshold),
        dpi=int(dpi),
    )
    _set_plot_style()
    ctx = _load_figure_context(fig_cfg)
    discovered = _discover_trait_views(ctx, fig_cfg)

    summary_dir = ensure_dir(ctx.figure_root / "summary")
    manifest: Dict[str, object] = {
        "sample_name": ctx.cfg.sample_name,
        "result_root": str(ctx.result_root),
        "figure_root": str(ctx.figure_root),
        "traits": {},
        "summary_figures": [],
    }

    summary_paths = _generate_sample_summary_figures(ctx, discovered, fig_cfg, summary_dir)
    manifest["summary_figures"] = [str(p) for p in summary_paths]

    for data in discovered:
        trait_fig_dir = ensure_dir(data.view_root / "figures")
        trait_files = _generate_trait_figures(ctx, data, fig_cfg, trait_fig_dir)
        manifest["traits"].setdefault(data.trait, {})[data.view] = [str(p) for p in trait_files]

    save_json(ctx.figure_root / "figure_manifest.json", manifest)
    return ctx.figure_root


def _normalize_optional_list(values: Optional[Sequence[str]]) -> Optional[List[str]]:
    if values is None:
        return None
    out: List[str] = []
    for value in values:
        if value is None:
            continue
        parts = [x.strip() for x in str(value).split(",") if x.strip()]
        out.extend(parts)
    return out or None


def _set_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#fbf8f2",
            "axes.edgecolor": "#d0c7b7",
            "axes.labelcolor": "#2d2a26",
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "figure.titlesize": 14,
            "font.size": 9,
            "grid.color": "#ddd4c6",
            "grid.alpha": 0.45,
            "grid.linestyle": "--",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "legend.frameon": False,
        }
    )


def _load_figure_context(fig_cfg: FigurePipelineConfig) -> FigureContext:
    config_path = fig_cfg.result_root / "config.snapshot.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config snapshot: {config_path}")
    cfg = load_config(config_path)
    sc = _import_scanpy()
    adata = sc.read_h5ad(cfg.inputs.adata)
    if cfg.inputs.spatial_key not in adata.obsm:
        raise KeyError(f"Spatial key {cfg.inputs.spatial_key!r} missing in {cfg.inputs.adata}")
    coords = np.asarray(adata.obsm[cfg.inputs.spatial_key], dtype=float)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError(f"Expected spatial coordinates with shape (n_spots, >=2), got {coords.shape}")
    figure_root = ensure_dir(fig_cfg.result_root / fig_cfg.output_dirname)
    return FigureContext(
        result_root=fig_cfg.result_root,
        figure_root=figure_root,
        cfg=cfg,
        adata=adata,
        coords=np.asarray(coords[:, :2], dtype=float),
        barcodes=adata.obs_names.astype(str).to_numpy(),
    )


def _discover_trait_views(ctx: FigureContext, fig_cfg: FigurePipelineConfig) -> List[TraitViewData]:
    traits_root = ctx.result_root / "traits"
    if not traits_root.exists():
        raise FileNotFoundError(f"Missing traits directory: {traits_root}")
    requested_traits = set(fig_cfg.traits or [])
    requested_views = set(fig_cfg.views or [])
    discovered: List[TraitViewData] = []

    for trait_dir in sorted([p for p in traits_root.iterdir() if p.is_dir()]):
        if requested_traits and trait_dir.name not in requested_traits:
            continue
        for view_dir in sorted([p for p in trait_dir.iterdir() if p.is_dir()]):
            if requested_views and view_dir.name not in requested_views:
                continue
            fields_root = view_dir / "fields"
            if not (fields_root / "summary_scales.csv").exists():
                continue
            discovered.append(_load_trait_view_data(ctx, trait_dir.name, view_dir.name, view_dir))

    if not discovered:
        raise ValueError("No trait/view outputs matched the requested filters.")
    return discovered


def _load_trait_view_data(
    ctx: FigureContext,
    trait: str,
    view: str,
    view_root: Path,
) -> TraitViewData:
    fields_root = view_root / "fields"
    summary_scales = pd.read_csv(fields_root / "summary_scales.csv").sort_values("scale").reset_index(drop=True)
    best_scale = _align_by_barcode(pd.read_csv(fields_root / "best_scale_per_spot.csv"), ctx.barcodes)

    scale_tables: Dict[int, pd.DataFrame] = {}
    for scale_path in sorted(fields_root.glob("scale_*.csv")):
        scale = int(scale_path.stem.split("_", 1)[1])
        scale_tables[scale] = _align_by_barcode(pd.read_csv(scale_path), ctx.barcodes)

    region_path = view_root / "regions" / "region_summary.csv"
    region_summary = pd.read_csv(region_path) if region_path.exists() else pd.DataFrame()

    topo_root = view_root / "topology"
    topology_stats = pd.read_csv(topo_root / "topology_stats.csv") if (topo_root / "topology_stats.csv").exists() else pd.DataFrame()
    topology_stability = pd.read_csv(topo_root / "topology_stability.csv") if (topo_root / "topology_stability.csv").exists() else pd.DataFrame()
    topology_peaks = pd.read_csv(topo_root / "topology_peaks.csv") if (topo_root / "topology_peaks.csv").exists() else pd.DataFrame()

    attrib_path = view_root / "attribution" / "top_region_genes.csv"
    attribution = pd.read_csv(attrib_path) if attrib_path.exists() else pd.DataFrame()

    selected_scale = _select_focus_scale(summary_scales)
    return TraitViewData(
        trait=trait,
        view=view,
        view_root=view_root,
        fields_root=fields_root,
        summary_scales=summary_scales,
        best_scale=best_scale,
        scale_tables=scale_tables,
        region_summary=region_summary,
        topology_stats=topology_stats,
        topology_stability=topology_stability,
        topology_peaks=topology_peaks,
        attribution=attribution,
        selected_scale=selected_scale,
    )


def _align_by_barcode(df: pd.DataFrame, barcodes: np.ndarray) -> pd.DataFrame:
    if "barcode" not in df.columns:
        return df
    indexed = df.drop_duplicates(subset=["barcode"]).set_index("barcode")
    aligned = indexed.reindex(barcodes)
    missing = aligned.index[aligned.isnull().all(axis=1)]
    if len(missing) > 0:
        raise ValueError(f"Failed to align output table to all barcodes; missing {len(missing)} rows.")
    aligned = aligned.reset_index().rename(columns={"index": "barcode"})
    return aligned


def _select_focus_scale(summary_scales: pd.DataFrame) -> int:
    ordered = summary_scales.copy()
    ordered = ordered.sort_values(
        by=["hotspot_frac", "min_q", "mean_z", "scale"],
        ascending=[False, True, False, False],
    ).reset_index(drop=True)
    return int(ordered.loc[0, "scale"])


def _generate_sample_summary_figures(
    ctx: FigureContext,
    discovered: List[TraitViewData],
    fig_cfg: FigurePipelineConfig,
    outdir: Path,
) -> List[Path]:
    paths: List[Path] = []
    preferred = _pick_one_view_per_trait(discovered)
    paths.append(_plot_trait_scale_heatmaps(preferred, outdir / "trait_scale_heatmaps.png", fig_cfg.dpi))
    paths.append(_plot_trait_best_summary(preferred, outdir / "trait_best_scale_summary.png", fig_cfg.dpi))

    cross_trait_dir = ctx.result_root / "cross_trait"
    components_path = cross_trait_dir / "trait_components.csv"
    region_matrix_path = cross_trait_dir / "region_matrix.csv"
    if components_path.exists():
        comp = pd.read_csv(components_path)
        paths.append(_plot_cross_trait_components(comp, outdir / "cross_trait_components_heatmap.png", fig_cfg.dpi))
    if region_matrix_path.exists():
        region_matrix = pd.read_csv(region_matrix_path)
        paths.append(
            _plot_cross_trait_region_heatmap(
                region_matrix,
                outdir / "cross_trait_region_heatmap_top.png",
                top_k=fig_cfg.cross_trait_top_regions,
                dpi=fig_cfg.dpi,
            )
        )
    return paths


def _pick_one_view_per_trait(discovered: List[TraitViewData]) -> List[TraitViewData]:
    chosen: Dict[str, TraitViewData] = {}
    for data in discovered:
        current = chosen.get(data.trait)
        if current is None:
            chosen[data.trait] = data
            continue
        if current.view != "unsigned" and data.view == "unsigned":
            chosen[data.trait] = data
    return [chosen[k] for k in sorted(chosen)]


def _plot_trait_scale_heatmaps(discovered: List[TraitViewData], outpath: Path, dpi: int) -> Path:
    scales = sorted({int(x) for data in discovered for x in data.summary_scales["scale"].tolist()})
    traits = [data.trait for data in discovered]
    min_q = np.full((len(traits), len(scales)), np.nan)
    hotspot = np.full((len(traits), len(scales)), np.nan)

    for i, data in enumerate(discovered):
        keyed = data.summary_scales.set_index("scale")
        for j, scale in enumerate(scales):
            if scale not in keyed.index:
                continue
            row = keyed.loc[scale]
            min_q[i, j] = -np.log10(max(float(row["min_q"]), 1e-12))
            hotspot[i, j] = float(row["hotspot_frac"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), dpi=dpi)
    _draw_heatmap(
        axes[0],
        min_q,
        row_labels=traits,
        col_labels=[str(s) for s in scales],
        title="Scale-Wise Significance (-log10 min q)",
        cmap="YlOrRd",
        colorbar_label="-log10(min q)",
    )
    _draw_heatmap(
        axes[1],
        hotspot,
        row_labels=traits,
        col_labels=[str(s) for s in scales],
        title="Scale-Wise Hotspot Fraction",
        cmap="YlGnBu",
        colorbar_label="hotspot fraction",
    )
    fig.suptitle("Trait x Scale Overview", y=1.02)
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_trait_best_summary(discovered: List[TraitViewData], outpath: Path, dpi: int) -> Path:
    rows = []
    for data in discovered:
        best = data.best_scale
        rows.append(
            {
                "trait": data.trait,
                "min_best_q": float(best["best_q"].min()),
                "soft_hits": int((best["best_q"] <= 0.10).sum()),
                "hard_hits": int(best["hotspot_best"].sum()) if "hotspot_best" in best.columns else int((best["best_q"] <= 0.05).sum()),
            }
        )
    df = pd.DataFrame(rows).sort_values("min_best_q").reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=dpi)
    x = np.arange(len(df))
    axes[0].bar(x, -np.log10(np.clip(df["min_best_q"], 1e-12, 1.0)), color="#ca6d37")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["trait"], rotation=45, ha="right")
    axes[0].set_ylabel("-log10(min best q)")
    axes[0].set_title("Best-Scale Summary")
    axes[0].grid(axis="y")

    width = 0.38
    axes[1].bar(x - width / 2, df["soft_hits"], width=width, color="#2c7c7a", label="q <= 0.10")
    axes[1].bar(x + width / 2, df["hard_hits"], width=width, color="#7d3b56", label="q <= 0.05")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["trait"], rotation=45, ha="right")
    axes[1].set_ylabel("spot count")
    axes[1].set_title("Best-Scale Hit Counts")
    axes[1].legend(loc="upper right")
    axes[1].grid(axis="y")

    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_cross_trait_components(df: pd.DataFrame, outpath: Path, dpi: int) -> Path:
    trait_col = df.columns[0]
    mat = df.set_index(trait_col)
    fig, ax = plt.subplots(figsize=(1.8 + 1.2 * mat.shape[1], 1.8 + 0.6 * mat.shape[0]), dpi=dpi)
    vmax = float(np.nanpercentile(np.abs(mat.to_numpy()), 98))
    if vmax <= 0:
        vmax = 1.0
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(np.arange(mat.shape[1]))
    ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(mat.shape[0]))
    ax.set_yticklabels(mat.index.tolist())
    ax.set_title("Cross-Trait Components")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("component loading")
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_cross_trait_region_heatmap(
    region_matrix: pd.DataFrame,
    outpath: Path,
    *,
    top_k: int,
    dpi: int,
) -> Path:
    if region_matrix.empty or region_matrix.shape[1] <= 1:
        raise ValueError("Cross-trait region matrix is empty.")
    trait_col = region_matrix.columns[0]
    mat = region_matrix.set_index(trait_col)
    values = mat.to_numpy(dtype=float)
    col_std = values.std(axis=0)
    col_max = np.abs(values).max(axis=0)
    order = np.argsort(-(col_std + 0.35 * col_max))[: min(top_k, values.shape[1])]
    sub = mat.iloc[:, order]
    z = _row_center_columns(sub.to_numpy(dtype=float))

    fig, ax = plt.subplots(figsize=(max(11, 0.28 * sub.shape[1]), 1.8 + 0.65 * sub.shape[0]), dpi=dpi)
    im = ax.imshow(z, aspect="auto", cmap="PuOr_r", vmin=-2.5, vmax=2.5)
    ax.set_xticks(np.arange(sub.shape[1]))
    ax.set_xticklabels([_short_cross_trait_key(c) for c in sub.columns], rotation=70, ha="right", fontsize=8)
    ax.set_yticks(np.arange(sub.shape[0]))
    ax.set_yticklabels(sub.index.tolist())
    ax.set_title("Top Cross-Trait Region Patterns")
    cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cbar.set_label("column-z region score")
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _row_center_columns(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    col_mean = arr.mean(axis=0, keepdims=True)
    col_std = arr.std(axis=0, keepdims=True)
    col_std[col_std < 1e-8] = 1.0
    return (arr - col_mean) / col_std


def _generate_trait_figures(
    ctx: FigureContext,
    data: TraitViewData,
    fig_cfg: FigurePipelineConfig,
    outdir: Path,
) -> List[Path]:
    files = []
    sig_rel_path, sig_rel_csv = _plot_significance_relevance_map(
        ctx,
        data,
        outdir / "significance_relevance_map.png",
        outdir / "significance_relevance_spots.csv",
        fig_cfg.dpi,
    )
    files.extend([sig_rel_path, sig_rel_csv])
    soft_sig_path, soft_sig_csv = _plot_soft_significance_map(
        ctx,
        data,
        outdir / "soft_significance_map.png",
        outdir / "soft_significance_spots.csv",
        fig_cfg.dpi,
    )
    files.extend([soft_sig_path, soft_sig_csv])
    if {"best_q_neg", "best_z_neg"}.issubset(set(data.best_scale.columns)):
        status_path, status_csv = _plot_v3_result_status_map(
            ctx,
            data,
            outdir / "v3_result_status_map.png",
            outdir / "v3_result_status_spots.csv",
            fig_cfg.soft_q_threshold,
            fig_cfg.dpi,
        )
        files.extend([status_path, status_csv])

    files = [
        *files,
        _plot_trait_dashboard(ctx, data, outdir / "trait_dashboard.png", fig_cfg.soft_q_threshold, fig_cfg.top_regions, fig_cfg.dpi),
        _plot_scale_grid(ctx, data, outdir / "multiscale_z_grid.png", fig_cfg.dpi),
        _plot_gene_attribution(ctx, data, outdir / "top_gene_attribution.png", fig_cfg.top_genes, fig_cfg.dpi),
    ]
    basin_path = _plot_basin_map(ctx, data, outdir / "topology_basin_map.png", fig_cfg.dpi)
    if basin_path is not None:
        files.append(basin_path)
    return files


def _plot_significance_relevance_map(
    ctx: FigureContext,
    data: TraitViewData,
    outpath: Path,
    csv_path: Path,
    dpi: int,
) -> Tuple[Path, Path]:
    best = data.best_scale
    focus = data.scale_tables.get(data.selected_scale)
    if focus is None:
        raise ValueError(f"Missing focus-scale table for scale={data.selected_scale}")

    significant = (
        best["hotspot_best"].to_numpy(dtype=bool)
        if "hotspot_best" in best.columns
        else (
            (best["best_q"].to_numpy(dtype=float) <= 0.05)
            & (best["best_z"].to_numpy(dtype=float) > 0)
        )
    )
    relevant = focus["hotspot"].to_numpy(dtype=bool) & (~significant)
    categories = np.full(ctx.coords.shape[0], "background", dtype=object)
    categories[relevant] = "relevant"
    categories[significant] = "significant"

    table = pd.DataFrame(
        {
            "barcode": ctx.barcodes,
            "category": categories,
            "is_significant": significant.astype(int),
            "is_relevant": relevant.astype(int),
            "focus_scale": int(data.selected_scale),
            "best_scale": best["best_scale"].to_numpy(dtype=int),
            "best_q": best["best_q"].to_numpy(dtype=float),
            "best_z": best["best_z"].to_numpy(dtype=float),
            "focus_q": focus["q_value"].to_numpy(dtype=float),
            "focus_z": focus["z_value"].to_numpy(dtype=float),
        }
    )
    table.to_csv(csv_path, index=False)

    bg_color = "#d7dbe2"
    rel_color = "#3f6ea8"
    sig_color = "#c7372f"

    fig, ax = plt.subplots(figsize=(7.8, 6.8), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    size = _point_size(ctx.coords.shape[0])
    background = categories == "background"
    ax.scatter(
        ctx.coords[background, 0],
        ctx.coords[background, 1],
        c=bg_color,
        s=size * 0.92,
        linewidths=0,
        alpha=0.88,
        rasterized=True,
    )
    if np.any(relevant):
        ax.scatter(
            ctx.coords[relevant, 0],
            ctx.coords[relevant, 1],
            c=rel_color,
            s=size * 1.04,
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
    ax.scatter(
        ctx.coords[significant, 0],
        ctx.coords[significant, 1],
        c=sig_color,
        s=size * 1.32,
        linewidths=0.35,
        edgecolors="#fffaf5",
        alpha=0.98,
        zorder=5,
        rasterized=True,
    )
    _finalize_spatial_axis(ax, ctx.coords)
    ax.set_title(f"{data.trait} Spatial Relevance Map", loc="left", pad=14, fontsize=14, fontweight="bold")
    ax.text(
        0.0,
        1.01,
        (
            f"view={data.view} | focus scale={data.selected_scale} | "
            f"significant n={int(significant.sum())} | relevant n={int(relevant.sum())}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color="#4e535b",
    )
    if int(significant.sum()) == 0:
        ax.text(
            0.985,
            0.02,
            "No strict multiscale-significant spots\nat best_q <= 0.05 in this run.",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#6a6762",
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#ddd4c6", "alpha": 0.96},
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", label=f"Background (n={int(background.sum())})", markerfacecolor=bg_color, markersize=7.5, markeredgewidth=0),
        Line2D([0], [0], marker="o", color="none", label=f"Relevant (n={int(relevant.sum())})", markerfacecolor=rel_color, markersize=7.8, markeredgewidth=0),
        Line2D([0], [0], marker="o", color="none", label=f"Significant (n={int(significant.sum())})", markerfacecolor=sig_color, markeredgecolor="#fffaf5", markersize=8.3, markeredgewidth=0.6),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        title="Spot Class",
        fontsize=9,
        title_fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#d9d2c5",
    )
    fig.savefig(outpath, dpi=dpi)
    fig.savefig(outpath.with_suffix(".pdf"))
    plt.close(fig)
    return outpath, csv_path


def _plot_soft_significance_map(
    ctx: FigureContext,
    data: TraitViewData,
    outpath: Path,
    csv_path: Path,
    dpi: int,
) -> Tuple[Path, Path]:
    best = data.best_scale
    focus = data.scale_tables.get(data.selected_scale)
    if focus is None:
        raise ValueError(f"Missing focus-scale table for scale={data.selected_scale}")

    best_q = best["best_q"].to_numpy(dtype=float)
    best_z = best["best_z"].to_numpy(dtype=float)
    strict = (
        best["hotspot_best"].to_numpy(dtype=bool)
        if "hotspot_best" in best.columns
        else ((best_q <= 0.05) & (best_z > 0))
    )
    candidate = (best_q <= 0.10) & (best_z > 0) & (~strict)
    relevant = focus["hotspot"].to_numpy(dtype=bool) & (~strict) & (~candidate)

    categories = np.full(ctx.coords.shape[0], "background", dtype=object)
    categories[relevant] = "relevant"
    categories[candidate] = "candidate"
    categories[strict] = "significant"

    table = pd.DataFrame(
        {
            "barcode": ctx.barcodes,
            "category": categories,
            "is_significant": strict.astype(int),
            "is_candidate": candidate.astype(int),
            "is_relevant": relevant.astype(int),
            "focus_scale": int(data.selected_scale),
            "best_scale": best["best_scale"].to_numpy(dtype=int),
            "best_q": best_q,
            "best_z": best_z,
            "focus_q": focus["q_value"].to_numpy(dtype=float),
            "focus_z": focus["z_value"].to_numpy(dtype=float),
        }
    )
    table.to_csv(csv_path, index=False)

    bg_color = "#d7dbe2"
    rel_color = "#3f6ea8"
    cand_color = "#ef7d57"
    sig_color = "#c7372f"

    fig, ax = plt.subplots(figsize=(7.8, 6.8), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    size = _point_size(ctx.coords.shape[0])
    background = categories == "background"
    ax.scatter(
        ctx.coords[background, 0],
        ctx.coords[background, 1],
        c=bg_color,
        s=size * 0.92,
        linewidths=0,
        alpha=0.88,
        rasterized=True,
    )
    if np.any(relevant):
        ax.scatter(
            ctx.coords[relevant, 0],
            ctx.coords[relevant, 1],
            c=rel_color,
            s=size * 1.02,
            linewidths=0,
            alpha=0.94,
            rasterized=True,
        )
    if np.any(candidate):
        ax.scatter(
            ctx.coords[candidate, 0],
            ctx.coords[candidate, 1],
            c=cand_color,
            s=size * 1.14,
            linewidths=0.35,
            edgecolors="#fffaf5",
            alpha=0.97,
            zorder=5,
            rasterized=True,
        )
    ax.scatter(
        ctx.coords[strict, 0],
        ctx.coords[strict, 1],
        c=sig_color,
        s=size * 1.28,
        linewidths=0.45,
        edgecolors="#fffaf5",
        alpha=0.99,
        zorder=6,
        rasterized=True,
    )
    _finalize_spatial_axis(ax, ctx.coords)
    ax.set_title(f"{data.trait} Candidate-Significance Map", loc="left", pad=14, fontsize=14, fontweight="bold")
    ax.text(
        0.0,
        1.01,
        (
            f"view={data.view} | focus scale={data.selected_scale} | "
            f"strict n={int(strict.sum())} | candidate n={int(candidate.sum())} | relevant n={int(relevant.sum())}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.5,
        color="#4e535b",
    )
    ax.text(
        0.985,
        0.02,
        "Candidate: 0.05 < best_q <= 0.10\nStrict: best_q <= 0.05",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#6a6762",
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#ddd4c6", "alpha": 0.96},
    )

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", label=f"Background (n={int(background.sum())})", markerfacecolor=bg_color, markersize=7.5, markeredgewidth=0),
        Line2D([0], [0], marker="o", color="none", label=f"Relevant (n={int(relevant.sum())})", markerfacecolor=rel_color, markersize=7.8, markeredgewidth=0),
        Line2D([0], [0], marker="o", color="none", label=f"Candidate q<=0.10 (n={int(candidate.sum())})", markerfacecolor=cand_color, markeredgecolor="#fffaf5", markersize=8.1, markeredgewidth=0.6),
        Line2D([0], [0], marker="o", color="none", label=f"Strict q<=0.05 (n={int(strict.sum())})", markerfacecolor=sig_color, markeredgecolor="#fffaf5", markersize=8.4, markeredgewidth=0.7),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        title="Spot Class",
        fontsize=9,
        title_fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#d9d2c5",
    )
    fig.savefig(outpath, dpi=dpi)
    fig.savefig(outpath.with_suffix(".pdf"))
    plt.close(fig)
    return outpath, csv_path


def _plot_v3_result_status_map(
    ctx: FigureContext,
    data: TraitViewData,
    outpath: Path,
    csv_path: Path,
    soft_q_threshold: float,
    dpi: int,
) -> Tuple[Path, Path]:
    best = data.best_scale
    best_q_pos = best["best_q_pos"].to_numpy(dtype=float) if "best_q_pos" in best.columns else best["best_q"].to_numpy(dtype=float)
    best_z_pos = best["best_z_pos"].to_numpy(dtype=float) if "best_z_pos" in best.columns else best["best_z"].to_numpy(dtype=float)
    best_q_neg = best["best_q_neg"].to_numpy(dtype=float)
    best_z_neg = best["best_z_neg"].to_numpy(dtype=float)

    strict_pos = (best_q_pos <= 0.05) & (best_z_pos > 0)
    strict_neg = (best_q_neg <= 0.05) & (best_z_neg < 0)
    candidate_pos = (best_q_pos > 0.05) & (best_q_pos <= soft_q_threshold) & (best_z_pos > 0)
    candidate_neg = (best_q_neg > 0.05) & (best_q_neg <= soft_q_threshold) & (best_z_neg < 0)

    categories = np.full(ctx.coords.shape[0], "background", dtype=object)
    categories[candidate_pos] = "candidate_enriched"
    neg_candidate_wins = candidate_neg & (~candidate_pos | (best_q_neg < best_q_pos))
    categories[neg_candidate_wins] = "candidate_depleted"
    categories[strict_pos] = "strict_enriched"
    neg_strict_wins = strict_neg & (~strict_pos | (best_q_neg < best_q_pos))
    categories[neg_strict_wins] = "strict_depleted"

    table = pd.DataFrame(
        {
            "barcode": ctx.barcodes,
            "category": categories,
            "is_strict_enriched": (categories == "strict_enriched").astype(int),
            "is_candidate_enriched": (categories == "candidate_enriched").astype(int),
            "is_strict_depleted": (categories == "strict_depleted").astype(int),
            "is_candidate_depleted": (categories == "candidate_depleted").astype(int),
            "best_scale_pos": best["best_scale_pos"].to_numpy(dtype=int) if "best_scale_pos" in best.columns else best["best_scale"].to_numpy(dtype=int),
            "best_z_pos": best_z_pos,
            "best_q_pos": best_q_pos,
            "best_scale_neg": best["best_scale_neg"].to_numpy(dtype=int),
            "best_z_neg": best_z_neg,
            "best_q_neg": best_q_neg,
        }
    )
    table.to_csv(csv_path, index=False)

    colors = {
        "background": "#d9dde4",
        "candidate_enriched": "#ef8f74",
        "strict_enriched": "#c9342c",
        "candidate_depleted": "#86aeda",
        "strict_depleted": "#245ea8",
    }
    labels = [
        ("background", "Background"),
        ("candidate_enriched", f"Candidate enriched q<={soft_q_threshold:.2f}"),
        ("strict_enriched", "Strict enriched q<=0.05"),
        ("candidate_depleted", f"Candidate depleted q<={soft_q_threshold:.2f}"),
        ("strict_depleted", "Strict depleted q<=0.05"),
    ]
    counts = {key: int(np.sum(categories == key)) for key, _ in labels}

    fig, ax = plt.subplots(figsize=(8.2, 7.0), dpi=dpi)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    size = _point_size(ctx.coords.shape[0])
    for key, _ in labels:
        mask = categories == key
        if not np.any(mask):
            continue
        is_background = key == "background"
        is_candidate = key.startswith("candidate")
        ax.scatter(
            ctx.coords[mask, 0],
            ctx.coords[mask, 1],
            c=colors[key],
            s=size * (0.9 if is_background else 1.12 if is_candidate else 1.3),
            linewidths=0 if is_background else 0.35,
            edgecolors="none" if is_background else "#fffaf5",
            alpha=0.92 if is_background else 0.98,
            zorder=1 if is_background else 4 if is_candidate else 6,
            rasterized=True,
        )
    _finalize_spatial_axis(ax, ctx.coords)
    ax.set_title(
        f"{data.trait} V3 Max-Statistic Spatial Result",
        loc="left",
        pad=14,
        fontsize=14,
        fontweight="bold",
    )
    ax.text(
        0.0,
        1.01,
        (
            f"view={data.view} | strict enriched={counts['strict_enriched']} | "
            f"candidate enriched={counts['candidate_enriched']} | "
            f"strict depleted={counts['strict_depleted']} | "
            f"candidate depleted={counts['candidate_depleted']}"
        ),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.8,
        color="#4e535b",
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label=f"{label} (n={counts[key]})",
            markerfacecolor=colors[key],
            markeredgecolor="#fffaf5" if key != "background" else "none",
            markeredgewidth=0.5,
            markersize=7.6,
        )
        for key, label in labels
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        title="Max-statistic class",
        fontsize=8.8,
        title_fontsize=9.2,
        frameon=True,
        facecolor="white",
        edgecolor="#d9d2c5",
    )
    fig.savefig(outpath, dpi=dpi)
    fig.savefig(outpath.with_suffix(".pdf"))
    plt.close(fig)
    return outpath, csv_path


def _plot_trait_dashboard(
    ctx: FigureContext,
    data: TraitViewData,
    outpath: Path,
    soft_q_threshold: float,
    top_regions: int,
    dpi: int,
) -> Path:
    fig = plt.figure(figsize=(16.5, 10.5), dpi=dpi, constrained_layout=True)
    axes = fig.subplot_mosaic(
        [["best_z", "best_scale", "best_q"], ["profile", "topology", "regions"]],
        empty_sentinel=".",
    )

    best = data.best_scale
    hard_mask = best["hotspot_best"].to_numpy(dtype=bool) if "hotspot_best" in best.columns else best["best_q"].to_numpy() <= 0.05
    soft_mask = best["best_q"].to_numpy() <= soft_q_threshold
    peak_nodes = _extract_peak_nodes(data.topology_peaks, data.selected_scale)

    _draw_spatial_continuous(
        axes["best_z"],
        ctx.coords,
        best["best_z"].to_numpy(dtype=float),
        title=f"{data.trait} | Best Z",
        cmap="magma",
        overlay_soft=soft_mask,
        overlay_hard=hard_mask,
        peak_nodes=peak_nodes,
        colorbar_label="best z",
    )
    _draw_spatial_best_scale(
        axes["best_scale"],
        ctx.coords,
        best["best_scale"].to_numpy(dtype=int),
        title=f"Best Scale (focus={data.selected_scale})",
    )
    _draw_spatial_continuous(
        axes["best_q"],
        ctx.coords,
        -np.log10(np.clip(best["best_q"].to_numpy(dtype=float), 1e-12, 1.0)),
        title=f"Best Q Landscape (soft q<={soft_q_threshold:.2f})",
        cmap="viridis",
        overlay_soft=soft_mask,
        overlay_hard=hard_mask,
        peak_nodes=peak_nodes,
        colorbar_label="-log10(best q)",
    )

    _draw_scale_profile(axes["profile"], data.summary_scales, data.selected_scale)
    _draw_topology_panel(axes["topology"], data.topology_stability, data.topology_peaks, data.selected_scale)
    _draw_top_regions_panel(axes["regions"], data.region_summary, top_regions=top_regions)

    min_best_q = float(best["best_q"].min())
    fig.suptitle(
        f"{ctx.cfg.sample_name} | {data.trait} [{data.view}] | min best q={min_best_q:.3g} | "
        f"soft hits={int(soft_mask.sum())} | hard hits={int(hard_mask.sum())}"
    )
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_scale_grid(ctx: FigureContext, data: TraitViewData, outpath: Path, dpi: int) -> Path:
    scales = sorted(data.scale_tables)
    n = len(scales)
    ncols = 3
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 4.3 * nrows), dpi=dpi, constrained_layout=True)
    axes_arr = np.atleast_1d(axes).ravel()

    all_z = np.concatenate([data.scale_tables[s]["z_value"].to_numpy(dtype=float) for s in scales])
    vmax = float(np.nanpercentile(np.abs(all_z), 98))
    if vmax <= 0:
        vmax = 1.0

    summary = data.summary_scales.set_index("scale")
    for ax, scale in zip(axes_arr, scales):
        scale_df = data.scale_tables[scale]
        row = summary.loc[scale]
        _draw_spatial_continuous(
            ax,
            ctx.coords,
            scale_df["z_value"].to_numpy(dtype=float),
            title=(
                f"scale={scale} | min q={float(row['min_q']):.3g}\n"
                f"hotspot={float(row['hotspot_frac']):.2%}"
            ),
            cmap="coolwarm",
            vmin=-vmax,
            vmax=vmax,
            colorbar_label="z",
        )
    for ax in axes_arr[n:]:
        ax.axis("off")

    fig.suptitle(f"{data.trait} [{data.view}] | Multiscale Z Maps", y=1.02)
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_gene_attribution(
    ctx: FigureContext,
    data: TraitViewData,
    outpath: Path,
    top_genes: int,
    dpi: int,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 6), dpi=dpi)
    if data.attribution.empty or data.region_summary.empty:
        ax.text(0.5, 0.5, "No attribution output available.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(outpath, dpi=dpi)
        plt.close(fig)
        return outpath

    target = data.region_summary.sort_values(["region_score", "acat_p"], ascending=[False, True]).iloc[0]
    filt = data.attribution["region_key"].astype(str) == str(target["region_key"])
    if "scale" in data.attribution.columns and "scale" in target.index:
        filt &= data.attribution["scale"].astype(int) == int(target["scale"])
    hits = data.attribution.loc[filt].copy()
    if hits.empty:
        ax.text(0.5, 0.5, "No attribution rows matched the top region.", ha="center", va="center")
        ax.axis("off")
        fig.savefig(outpath, dpi=dpi)
        plt.close(fig)
        return outpath

    score_col = "leave_one_out_delta" if "leave_one_out_delta" in hits.columns else "unsigned_contribution"
    hits = hits.sort_values(score_col, ascending=False).head(top_genes).iloc[::-1]
    colors = plt.cm.copper(np.linspace(0.35, 0.95, len(hits)))
    ax.barh(hits["gene"].astype(str), hits[score_col].to_numpy(dtype=float), color=colors)
    ax.set_xlabel(score_col)
    ax.set_title(
        f"Top Genes | {_short_region_row(target)}\n"
        f"trait={data.trait}, view={data.view}"
    )
    ax.grid(axis="x")
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _plot_basin_map(ctx: FigureContext, data: TraitViewData, outpath: Path, dpi: int) -> Optional[Path]:
    basin_path = data.view_root / "topology" / f"assignments_scale_{data.selected_scale}.csv"
    if not basin_path.exists():
        return None
    basin_df = pd.read_csv(basin_path)
    assignments = _load_basin_assignments_for_plot(basin_df, ctx.barcodes, basin_path)
    if assignments.shape[0] != ctx.coords.shape[0]:
        return None
    scale_df = data.scale_tables.get(data.selected_scale)
    if scale_df is None:
        return None

    basin_stats = (
        pd.DataFrame(
            {
                "basin": assignments,
                "z_value": scale_df["z_value"].to_numpy(dtype=float),
            }
        )
        .groupby("basin", as_index=False)
        .agg(n_spots=("basin", "size"), mean_z=("z_value", "mean"), max_z=("z_value", "max"))
        .sort_values(["mean_z", "n_spots"], ascending=[False, False])
    )
    keep = basin_stats.head(7)["basin"].astype(int).tolist()
    remapped = np.full(assignments.shape[0], -1, dtype=int)
    for idx, basin in enumerate(keep):
        remapped[assignments == basin] = idx

    cmap = ListedColormap(["#d9d2c5", "#4f6d7a", "#c06c50", "#8f6f8f", "#5e8c61", "#9d5c63", "#2c7c7a", "#d9a441"])
    norm = BoundaryNorm(np.arange(-1.5, len(keep) + 0.5), cmap.N)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=dpi)
    order = np.argsort(remapped)
    sc = ax.scatter(
        ctx.coords[order, 0],
        ctx.coords[order, 1],
        c=remapped[order],
        cmap=cmap,
        norm=norm,
        s=_point_size(ctx.coords.shape[0]),
        linewidths=0,
        alpha=0.95,
    )
    peak_nodes = _extract_peak_nodes(data.topology_peaks, data.selected_scale)
    if len(peak_nodes) > 0:
        peak_nodes = peak_nodes[(peak_nodes >= 0) & (peak_nodes < ctx.coords.shape[0])]
        ax.scatter(
            ctx.coords[peak_nodes, 0],
            ctx.coords[peak_nodes, 1],
            marker="*",
            s=90,
            c="#fff7e8",
            edgecolors="#2d2a26",
            linewidths=0.8,
            zorder=5,
        )
    _finalize_spatial_axis(ax, ctx.coords)
    ax.set_title(f"Top Basins at Scale {data.selected_scale}")
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, ticks=np.arange(-1, len(keep)))
    cbar.ax.set_yticklabels(["other"] + [f"B{i+1}" for i in range(len(keep))])
    fig.savefig(outpath, dpi=dpi)
    plt.close(fig)
    return outpath


def _load_basin_assignments_for_plot(
    basin_df: pd.DataFrame,
    barcodes: np.ndarray,
    basin_path: Path,
) -> np.ndarray:
    basin_col = "basin_id" if "basin_id" in basin_df.columns else "assignment"
    if basin_col not in basin_df.columns:
        raise ValueError(
            f"Could not find basin_id or assignment in {basin_path}. "
            f"Columns: {list(basin_df.columns)}"
        )
    if "barcode" not in basin_df.columns:
        if len(basin_df) != len(barcodes):
            raise ValueError(
                f"Legacy basin assignment table {basin_path} has no barcode column and "
                f"length {len(basin_df)} != n_spots {len(barcodes)}."
            )
        return basin_df[basin_col].to_numpy(dtype=int)
    work = basin_df.copy()
    work["barcode"] = work["barcode"].astype(str)
    duplicated = work.loc[work["barcode"].duplicated(), "barcode"].unique().tolist()
    if duplicated:
        raise ValueError(f"Basin assignment table {basin_path} contains duplicated barcodes: {duplicated[:5]}")
    expected = pd.Index(np.asarray(barcodes, dtype=str))
    observed = pd.Index(work["barcode"].to_numpy(dtype=str))
    missing = expected.difference(observed)
    extra = observed.difference(expected)
    if len(missing) or len(extra):
        raise ValueError(
            f"Basin assignment table {basin_path} cannot be aligned: "
            f"missing={len(missing)}, extra={len(extra)}."
        )
    return work.set_index("barcode").loc[expected, basin_col].to_numpy(dtype=int)


def _draw_spatial_continuous(
    ax,
    coords: np.ndarray,
    values: np.ndarray,
    *,
    title: str,
    cmap: str,
    colorbar_label: str,
    overlay_soft: Optional[np.ndarray] = None,
    overlay_hard: Optional[np.ndarray] = None,
    peak_nodes: Optional[np.ndarray] = None,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    arr = np.asarray(values, dtype=float)
    if vmin is None or vmax is None:
        lo, hi = np.nanpercentile(arr, [1, 99])
        if np.allclose(lo, hi):
            lo -= 1.0
            hi += 1.0
        vmin = float(lo if vmin is None else vmin)
        vmax = float(hi if vmax is None else vmax)
    order = np.argsort(arr)
    sc = ax.scatter(
        coords[order, 0],
        coords[order, 1],
        c=arr[order],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=_point_size(coords.shape[0]),
        linewidths=0,
        alpha=0.95,
    )
    if overlay_soft is not None and np.any(overlay_soft):
        ax.scatter(
            coords[overlay_soft, 0],
            coords[overlay_soft, 1],
            facecolors="none",
            edgecolors="#f5f1e8",
            s=_point_size(coords.shape[0]) * 1.8,
            linewidths=0.4,
            alpha=0.8,
        )
    if overlay_hard is not None and np.any(overlay_hard):
        ax.scatter(
            coords[overlay_hard, 0],
            coords[overlay_hard, 1],
            c="#d95f02",
            s=_point_size(coords.shape[0]) * 1.15,
            linewidths=0,
            alpha=0.95,
        )
    if peak_nodes is not None and len(peak_nodes) > 0:
        peak_nodes = peak_nodes[(peak_nodes >= 0) & (peak_nodes < coords.shape[0])]
        ax.scatter(
            coords[peak_nodes, 0],
            coords[peak_nodes, 1],
            marker="*",
            s=75,
            c="#fff7e8",
            edgecolors="#2d2a26",
            linewidths=0.7,
            zorder=5,
        )
    _finalize_spatial_axis(ax, coords)
    ax.set_title(title)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(colorbar_label)


def _draw_spatial_best_scale(ax, coords: np.ndarray, scales: np.ndarray, *, title: str) -> None:
    unique_scales = sorted(np.unique(scales).tolist())
    cmap = ListedColormap(["#355c7d", "#5a7d7c", "#91a75c", "#d9a441", "#c06c50", "#8b4f65", "#56445d"][: len(unique_scales)])
    boundaries = np.arange(len(unique_scales) + 1) - 0.5
    mapped = np.array([unique_scales.index(int(x)) for x in scales], dtype=int)
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=mapped,
        cmap=cmap,
        norm=BoundaryNorm(boundaries, cmap.N),
        s=_point_size(coords.shape[0]),
        linewidths=0,
        alpha=0.95,
    )
    _finalize_spatial_axis(ax, coords)
    ax.set_title(title)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.02, ticks=np.arange(len(unique_scales)))
    cbar.ax.set_yticklabels([str(x) for x in unique_scales])
    cbar.set_label("scale")


def _draw_scale_profile(ax, summary_scales: pd.DataFrame, selected_scale: int) -> None:
    summary = summary_scales.sort_values("scale").reset_index(drop=True)
    x = summary["scale"].to_numpy(dtype=int)
    y_hotspot = summary["hotspot_frac"].to_numpy(dtype=float)
    y_q = -np.log10(np.clip(summary["min_q"].to_numpy(dtype=float), 1e-12, 1.0))
    low_var = summary["low_variance_frac"].to_numpy(dtype=float) if "low_variance_frac" in summary.columns else None

    ax.plot(x, y_hotspot, marker="o", lw=2.0, color="#2c7c7a", label="hotspot fraction")
    low_var_handle = None
    if low_var is not None:
        low_var_handle = ax.bar(x, low_var, color="#d6cec1", width=0.8, alpha=0.6, label="low-variance fraction")
    ax.set_xlabel("scale")
    ax.set_ylabel("hotspot fraction")
    ax.set_title("Scale Profile")
    ax.grid(axis="y")
    ax.axvline(selected_scale, color="#2d2a26", ls="--", lw=1.1)

    ax2 = ax.twinx()
    ax2.plot(x, y_q, marker="s", lw=1.8, color="#ca6d37", label="-log10(min q)")
    ax2.set_ylabel("-log10(min q)")

    handles, labels = [], []
    for source_ax in [ax, ax2]:
        src_handles, src_labels = source_ax.get_legend_handles_labels()
        for handle, label in zip(src_handles, src_labels):
            if not label or label.startswith("_"):
                continue
            handles.append(handle)
            labels.append(label)
    if low_var_handle is not None and "low-variance fraction" not in labels:
        handles.append(low_var_handle)
        labels.append("low-variance fraction")
    ax.legend(handles, labels, loc="upper left")


def _draw_topology_panel(ax, stability: pd.DataFrame, peaks: pd.DataFrame, selected_scale: int) -> None:
    if stability.empty:
        ax.text(0.5, 0.5, "No topology output.", ha="center", va="center")
        ax.axis("off")
        return
    stability = stability.sort_values(["scale_left", "scale_right"]).reset_index(drop=True)
    x = np.arange(len(stability), dtype=float)
    labels = [f"{int(r.scale_left)}->{int(r.scale_right)}" for r in stability.itertuples()]
    ax.plot(x, stability["IoU"], marker="o", lw=2.0, color="#7d3b56", label="basin IoU")
    if "Jaccard_boundary" in stability.columns:
        ax.plot(x, stability["Jaccard_boundary"], marker="s", lw=1.8, color="#4f6d7a", label="boundary Jaccard")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("agreement")
    ax.set_title(f"Topology Stability (focus scale={selected_scale})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y")
    if not peaks.empty:
        counts = peaks.groupby("scale").size().reset_index(name="n_peaks")
        summary = ", ".join(f"s{int(r.scale)}={int(r.n_peaks)}" for r in counts.itertuples())
        ax.text(
            0.98,
            0.06,
            f"peaks: {summary}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="#5f574e",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#f5efe1", "ec": "#d8cfbf", "alpha": 0.9},
        )
    ax.legend(loc="lower left")


def _draw_top_regions_panel(ax, region_summary: pd.DataFrame, *, top_regions: int) -> None:
    if region_summary.empty:
        ax.text(0.5, 0.5, "No region summary output.", ha="center", va="center")
        ax.axis("off")
        return
    hits = region_summary.sort_values(["region_score", "acat_p"], ascending=[False, True]).head(top_regions).iloc[::-1]
    labels = [_short_region_row(row) for _, row in hits.iterrows()]
    colors = ["#c06c50" if rt == "annotation" else "#4f6d7a" for rt in hits["region_type"].astype(str)]
    ax.barh(labels, hits["region_score"].to_numpy(dtype=float), color=colors)
    ax.set_xlabel("region score")
    ax.set_title("Top Regions")
    ax.grid(axis="x")


def _draw_heatmap(
    ax,
    values: np.ndarray,
    *,
    row_labels: List[str],
    col_labels: List[str],
    title: str,
    cmap: str,
    colorbar_label: str,
) -> None:
    arr = np.asarray(values, dtype=float)
    masked = np.ma.masked_invalid(arr)
    im = ax.imshow(masked, aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("scale")
    ax.set_title(title)
    for i in range(masked.shape[0]):
        for j in range(masked.shape[1]):
            if np.ma.is_masked(masked[i, j]):
                continue
            text = f"{float(masked[i, j]):.2f}"
            ax.text(j, i, text, ha="center", va="center", color="black", fontsize=8)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(colorbar_label)


def _extract_peak_nodes(peak_table: pd.DataFrame, scale: int) -> np.ndarray:
    if peak_table.empty:
        return np.array([], dtype=int)
    mask = peak_table["scale"].astype(int) == int(scale)
    return peak_table.loc[mask, "peak_node"].astype(int).to_numpy()


def _short_cross_trait_key(key: str) -> str:
    parts = str(key).split("::")
    if len(parts) >= 5 and parts[-1].startswith("scale_"):
        return f"{parts[1]}:{parts[2]}@{parts[-1].replace('scale_', 's')}"
    return str(key)


def _short_region_row(row: pd.Series) -> str:
    region_type = str(row.get("region_type", "region"))
    group = str(row.get("region_group", ""))
    label = str(row.get("region_label", ""))
    scale = int(row.get("scale", -1))
    if region_type == "annotation":
        return f"{group}:{label}@s{scale}"
    return f"{label}@s{scale}"


def _point_size(n_spots: int) -> float:
    if n_spots <= 3000:
        return 18.0
    if n_spots <= 10000:
        return 8.0
    if n_spots <= 50000:
        return 3.5
    return 2.0


def _finalize_spatial_axis(ax, coords: np.ndarray) -> None:
    ax.set_aspect("equal")
    ax.invert_yaxis()
    pad_x = 0.02 * max(1.0, float(np.ptp(coords[:, 0])))
    pad_y = 0.02 * max(1.0, float(np.ptp(coords[:, 1])))
    ax.set_xlim(float(coords[:, 0].min()) - pad_x, float(coords[:, 0].max()) + pad_x)
    ax.set_ylim(float(coords[:, 1].max()) + pad_y, float(coords[:, 1].min()) - pad_y)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generate advanced figures from a completed GWAS-to-spatial run.")
    parser.add_argument("--result-root", required=True, help="Completed result folder, e.g. output_dir/sample_name")
    parser.add_argument("--traits", default=None, help="Comma-separated trait filter. Default: all")
    parser.add_argument("--views", default=None, help="Comma-separated view filter. Default: all")
    parser.add_argument("--output-dirname", default="figures", help="Figure directory name under result root.")
    parser.add_argument("--top-regions", type=int, default=12, help="Top regions to show in trait dashboards.")
    parser.add_argument("--top-genes", type=int, default=15, help="Top genes to show for the strongest region.")
    parser.add_argument("--cross-trait-top-regions", type=int, default=30, help="Number of top cross-trait regions to show.")
    parser.add_argument("--soft-q-thr", type=float, default=0.10, help="Soft q threshold for visual overlays.")
    parser.add_argument("--dpi", type=int, default=300, help="Figure DPI.")
    args = parser.parse_args(argv)

    traits = _normalize_optional_list([args.traits] if args.traits else None)
    views = _normalize_optional_list([args.views] if args.views else None)
    run_figure_pipeline(
        args.result_root,
        traits=traits,
        views=views,
        output_dirname=args.output_dirname,
        top_regions=args.top_regions,
        top_genes=args.top_genes,
        cross_trait_top_regions=args.cross_trait_top_regions,
        soft_q_threshold=args.soft_q_thr,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
