from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .config import PipelineConfig, TraitSpec, load_config
from .cross_trait import run_cross_trait_decomposition
from .field import TraitFieldResult, infer_multiscale_fields
from .gene_stats import compute_gene_matching_stats
from .gene_attribution import attribute_genes_to_regions
from .graph_builder import GraphBuildResult, build_multiview_graph, summarize_diffusion_scales
from .io_utils import (
    SampleData,
    ensure_dir,
    load_sample_data,
    save_json,
    snapshot_config_text,
    write_dataframe,
)
from .logging_utils import setup_logger
from .regions import build_regions, summarize_regions
from .topology import TopologyResult, run_topology
from .trait_prior import (
    TraitPriorResult,
    _derive_unsigned_weights,
    _resolve_p_column,
    build_trait_prior,
)


def run_pipeline(config: PipelineConfig | str | Path) -> None:
    cfg = load_config(config) if not isinstance(config, PipelineConfig) else config
    sample_root = cfg.output_dir / cfg.sample_name
    if sample_root.exists() and any(sample_root.iterdir()) and not cfg.overwrite:
        raise FileExistsError(
            f"Results already exist: {sample_root}. Choose a new sample_name or output_dir. "
            "Explicit pipeline.overwrite: true permits rewriting files without deleting stale outputs."
        )
    ensure_dir(sample_root)
    log_path = sample_root / "logs" / "pipeline.log"
    logger = setup_logger(log_path)
    logger.info("Starting advanced spatial trait pipeline for sample=%s", cfg.sample_name)
    ensure_dir(sample_root / "logs")
    from gwascape.provenance import write_config_snapshot
    write_config_snapshot(sample_root, cfg)

    if cfg.dry_run:
        save_json(
            sample_root / "dry_run_plan.json",
            {
                "sample_name": cfg.sample_name,
                "traits": [t.name for t in cfg.traits],
                "output_dir": str(sample_root),
            },
        )
        logger.info("Dry-run complete. Wrote execution plan to %s", sample_root / "dry_run_plan.json")
        return

    sample = load_sample_data(cfg.inputs)
    _write_sample_manifest(sample_root, cfg, sample)
    from gwascape.provenance import write_run_metadata
    write_run_metadata(sample_root, cfg)

    graph = _run_graph_stage(sample_root, sample, cfg)
    gene_stats = compute_gene_matching_stats(
        sample,
        graph.spatial_graph,
        cfg.null_model,
        fused_graph=graph.adjacency,
    )
    write_dataframe(sample_root / "sample" / "gene_matching_stats.csv", gene_stats)
    all_region_tables: List[pd.DataFrame] = []
    trait_manifest_rows: List[Dict[str, object]] = []

    for trait in cfg.traits:
        logger.info("Processing trait=%s", trait.name)
        trait_root = ensure_dir(sample_root / "traits" / trait.name)
        prior = build_trait_prior(trait, sample, gene_stats, cfg.trait_field, cfg.null_model)
        prior_dir = ensure_dir(trait_root / "prior")
        _write_prior_outputs(prior_dir, sample, prior, cfg.trait_field, cfg.null_model)

        view_tables = _run_trait_views(
            cfg=cfg,
            sample=sample,
            graph=graph,
            trait=trait,
            prior=prior,
            trait_root=trait_root,
            logger=logger,
        )
        all_region_tables.extend(view_tables)
        trait_manifest_rows.append(
            {
                "trait": trait.name,
                "n_used_genes": len(prior.used_genes),
                "n_control_sets": int(prior.control_gene_sets.shape[0]),
                "trait_root": str(trait_root),
            }
        )

    if trait_manifest_rows:
        write_dataframe(sample_root / "trait_manifest.csv", pd.DataFrame(trait_manifest_rows))
    if all_region_tables:
        write_dataframe(sample_root / "all_region_summary.csv", pd.concat(all_region_tables, axis=0, ignore_index=True))

    if cfg.cross_trait.enabled:
        cross = run_cross_trait_decomposition(all_region_tables, cfg.cross_trait)
        if cross is not None:
            cross_dir = ensure_dir(sample_root / "cross_trait")
            write_dataframe(cross_dir / "region_matrix.csv", cross.matrix)
            write_dataframe(cross_dir / "trait_components.csv", cross.trait_components)
            write_dataframe(cross_dir / "region_loadings.csv", cross.region_loadings)
            save_json(cross_dir / "metadata.json", cross.metadata)
            logger.info("Cross-trait decomposition completed with %d components.", cross.metadata["n_components"])
        else:
            logger.info("Cross-trait decomposition skipped; not enough shared region data.")

    logger.info("Advanced pipeline completed. Outputs written to %s", sample_root)


def _run_graph_stage(sample_root: Path, sample: SampleData, cfg: PipelineConfig) -> GraphBuildResult:
    graph_dir = ensure_dir(sample_root / "sample" / "graph")
    excluded_expression_genes = _collect_trait_gene_names(cfg)
    graph = build_multiview_graph(
        sample,
        cfg.graph,
        excluded_expression_genes=excluded_expression_genes,
    )
    sp.save_npz(graph_dir / "adjacency_fused.npz", graph.adjacency)
    sp.save_npz(graph_dir / "random_walk.npz", graph.random_walk)
    np.save(graph_dir / "expression_embedding.npy", graph.expression_embedding)
    if sample.image_features is not None:
        np.save(graph_dir / "image_features.npy", sample.image_features)
    scale_metrics = summarize_diffusion_scales(graph.random_walk, sample.coords, cfg.trait_field.scales)
    write_dataframe(graph_dir / "diffusion_scale_metrics.csv", scale_metrics)
    save_json(
        graph_dir / "graph_summary.json",
        {
            "weights": graph.component_weights,
            "stats": graph.component_stats,
            "expression_graph_metadata": graph.expression_graph_metadata,
            "n_trait_genes_requested_for_expression_exclusion": int(len(excluded_expression_genes)),
            "n_nodes": int(graph.adjacency.shape[0]),
        },
    )
    return graph


def _collect_trait_gene_names(cfg: PipelineConfig) -> set[str]:
    if not cfg.graph.exclude_trait_genes_from_expression:
        return set()
    genes: set[str] = set()
    for trait in cfg.traits:
        table = pd.read_csv(trait.magma_csv)
        if trait.gene_col not in table.columns or trait.score_col not in table.columns:
            continue
        raw_scores = pd.to_numeric(table[trait.score_col], errors="coerce").to_numpy()
        mask = np.isfinite(raw_scores)
        if not np.any(mask):
            continue
        table = table.loc[mask].copy()
        p_col = _resolve_p_column(table, trait)
        if p_col is not None:
            p_values = pd.to_numeric(table[p_col], errors="coerce").to_numpy(dtype=float)
        else:
            p_values = np.full(table.shape[0], np.nan, dtype=float)
        weights = _derive_unsigned_weights(
            raw_scores=raw_scores[mask],
            p_values=p_values,
            mode=trait.unsigned_weight_mode,
        )
        table["_gene_upper"] = table[trait.gene_col].dropna().astype(str).str.upper()
        table["_weight_unsigned"] = weights
        table = (
            table.dropna(subset=["_gene_upper"])
            .sort_values("_weight_unsigned", ascending=False)
            .drop_duplicates("_gene_upper")
        )
        if trait.top_n is not None:
            table = table.iloc[: trait.top_n]
        genes.update(table["_gene_upper"].dropna().astype(str).tolist())
    return genes


def _run_trait_views(
    cfg: PipelineConfig,
    sample: SampleData,
    graph: GraphBuildResult,
    trait: TraitSpec,
    prior: TraitPriorResult,
    trait_root: Path,
    logger,
) -> List[pd.DataFrame]:
    region_tables: List[pd.DataFrame] = []
    view_specs = []
    if cfg.trait_field.use_signed_scores:
        view_specs.append(("signed", prior.signed_score, prior.control_signed))
    if cfg.trait_field.use_unsigned_scores:
        view_specs.append(("unsigned", prior.unsigned_score, prior.control_unsigned))

    for view_name, observed_score, control_scores in view_specs:
        logger.info("  view=%s", view_name)
        view_root = ensure_dir(trait_root / view_name)
        fields = infer_multiscale_fields(
            observed_score=observed_score,
            control_scores=control_scores,
            random_walk=graph.random_walk,
            scales=cfg.trait_field.scales,
            cfg=cfg.trait_field,
        )
        _write_field_outputs(view_root / "fields", sample, fields)

        topology = None
        if cfg.topology.enabled:
            topology = run_topology(fields, graph.adjacency, graph.random_walk, cfg.topology)
            _write_topology_outputs(view_root / "topology", topology, sample.barcodes)

        regions, memberships = build_regions(
            barcodes=sample.barcodes,
            obs=sample.adata.obs.copy(),
            topology=topology,
            cfg=cfg.regions,
        )
        region_summary = summarize_regions(trait.name, view_name, fields, regions, cfg.regions)
        region_tables.append(region_summary)
        region_dir = ensure_dir(view_root / "regions")
        write_dataframe(region_dir / "region_summary.csv", region_summary)
        if cfg.regions.save_spot_memberships and not memberships.empty:
            write_dataframe(region_dir / "spot_memberships.csv", memberships)

        if cfg.attribution.enabled:
            attrib = attribute_genes_to_regions(
                sample=sample,
                prior=prior,
                region_summary=region_summary,
                regions=regions,
                cfg=cfg.attribution,
                view_name=view_name,
            )
            if not attrib.empty:
                write_dataframe(view_root / "attribution" / "top_region_genes.csv", attrib)
    return region_tables


def _write_sample_manifest(sample_root: Path, cfg: PipelineConfig, sample: SampleData) -> None:
    sample_dir = ensure_dir(sample_root / "sample")
    save_json(
        sample_dir / "sample_manifest.json",
        {
            "sample_name": cfg.sample_name,
            "n_spots": int(sample.adata.n_obs),
            "n_genes": int(sample.adata.n_vars),
            "adata": str(cfg.inputs.adata),
            "spatial_key": cfg.inputs.spatial_key,
            "expression_layer": cfg.inputs.expression_layer,
            "normalize_expression": bool(cfg.inputs.normalize_expression),
            "gene_name_column": cfg.inputs.gene_name_column,
            "n_unique_pipeline_gene_names": int(pd.Series(sample.gene_names.astype(str)).nunique()),
            "n_duplicated_pipeline_gene_names": int(pd.Series(sample.gene_names.astype(str)).duplicated().sum()),
            "image_features_enabled": bool(sample.image_features is not None),
        },
    )


def _write_prior_outputs(outdir: Path, sample: SampleData, prior: TraitPriorResult, field_cfg, null_cfg) -> None:
    ensure_dir(outdir)
    write_dataframe(outdir / "used_trait_genes.csv", prior.trait_table)
    prior_scores = pd.DataFrame(
        {
            "barcode": sample.barcodes,
            "signed_score": prior.signed_score,
            "unsigned_score": prior.unsigned_score,
        }
    )
    write_dataframe(outdir / "spot_prior_scores.csv", prior_scores)
    np.save(outdir / "control_gene_sets.npy", prior.control_gene_sets)
    np.save(outdir / "control_scores_signed.npy", prior.control_signed)
    np.save(outdir / "control_scores_unsigned.npy", prior.control_unsigned)
    save_json(
        outdir / "score_transform_metadata.json",
        {
            "observed_and_null_use_identical_transform": True,
            "gene_standardization_across_spots": bool(field_cfg.zscore_genes),
            "weighted_average_denominator": "sum_abs_winsorized_weights",
            "spot_score_transform": "robust_zscore",
            "positive_clip": bool(field_cfg.positive_clip),
            "winsor_q_low": float(field_cfg.winsor_q_low),
            "winsor_q_high": float(field_cfg.winsor_q_high),
            "control_weight_order": "same positions as matched trait genes",
            "null_match_on_config": list(null_cfg.match_on),
            "null_match_on_effective": list(prior.control_match_on),
            "null_match_trait_correlation": bool(null_cfg.match_trait_correlation),
        },
    )


def _write_field_outputs(outdir: Path, sample: SampleData, fields: TraitFieldResult) -> None:
    ensure_dir(outdir)
    write_dataframe(outdir / "summary_scales.csv", fields.summary_table)
    best = fields.best_scale_table.copy()
    best.insert(0, "barcode", sample.barcodes)
    write_dataframe(outdir / "best_scale_per_spot.csv", best)
    for scale, res in fields.scale_results.items():
        df = pd.DataFrame(
            {
                "barcode": sample.barcodes,
                "observed": res.observed,
                "null_mean": res.null_mean,
                "null_std": res.null_std,
                "z_value": res.z_value,
                "p_value": res.p_value,
                "q_value": res.q_value,
                "p_value_lower": res.p_value_lower,
                "q_value_lower": res.q_value_lower,
                "hotspot": res.hotspot,
                "coldspot": res.coldspot,
            }
        )
        write_dataframe(outdir / f"scale_{int(scale)}.csv", df)


def _write_topology_outputs(outdir: Path, topology: TopologyResult, barcodes: np.ndarray) -> None:
    ensure_dir(outdir)
    barcodes = np.asarray(barcodes, dtype=str)
    node_index = np.arange(len(barcodes), dtype=int)
    write_dataframe(outdir / "topology_stats.csv", topology.stats_table)
    peak_table = topology.peak_table.copy()
    if not peak_table.empty:
        if "peak_node" not in peak_table.columns:
            raise ValueError("Topology peak table must contain a peak_node column.")
        peak_nodes = _validate_node_indices(peak_table["peak_node"], len(barcodes), "topology peaks")
        if "peak_barcode" in peak_table.columns:
            saved = peak_table["peak_barcode"].astype(str).to_numpy()
            expected = barcodes[peak_nodes]
            if not np.array_equal(saved, expected):
                raise ValueError("Topology peak_table peak_barcode values do not match peak_node indices.")
        else:
            insert_at = list(peak_table.columns).index("peak_node")
            peak_table.insert(insert_at, "peak_barcode", barcodes[peak_nodes])
    write_dataframe(outdir / "topology_peaks.csv", peak_table)
    write_dataframe(outdir / "topology_stability.csv", topology.stability_table)
    for scale, arr in topology.assignments_by_scale.items():
        assignments = np.asarray(arr, dtype=int)
        if assignments.shape[0] != len(barcodes):
            raise ValueError(
                f"Topology assignments for scale {int(scale)} have length {assignments.shape[0]}, "
                f"expected {len(barcodes)}."
            )
        write_dataframe(
            outdir / f"assignments_scale_{int(scale)}.csv",
            pd.DataFrame({"barcode": barcodes, "basin_id": assignments, "node": node_index}),
        )
    for scale, arr in topology.boundary_nodes_by_scale.items():
        nodes = _validate_node_indices(arr, len(barcodes), f"boundary nodes scale {int(scale)}")
        write_dataframe(
            outdir / f"boundary_nodes_scale_{int(scale)}.csv",
            pd.DataFrame({"barcode": barcodes[nodes], "boundary_node": nodes}),
        )
    for scale, edges in topology.boundary_edges_by_scale.items():
        assignments = np.asarray(topology.assignments_by_scale[int(scale)], dtype=int)
        validated_edges = _validate_boundary_edges(edges, assignments, f"boundary edges scale {int(scale)}")
        if validated_edges.size:
            edge_df = pd.DataFrame(
                {
                    "source_barcode": barcodes[validated_edges[:, 0]],
                    "target_barcode": barcodes[validated_edges[:, 1]],
                    "source_node": validated_edges[:, 0],
                    "target_node": validated_edges[:, 1],
                    "source_basin": assignments[validated_edges[:, 0]],
                    "target_basin": assignments[validated_edges[:, 1]],
                }
            )
        else:
            edge_df = pd.DataFrame(
                columns=[
                    "source_barcode",
                    "target_barcode",
                    "source_node",
                    "target_node",
                    "source_basin",
                    "target_basin",
                ]
            )
        write_dataframe(outdir / f"boundary_edges_scale_{int(scale)}.csv", edge_df)


def _validate_node_indices(values, n_spots: int, label: str) -> np.ndarray:
    raw = pd.to_numeric(pd.Series(values), errors="coerce")
    if raw.isna().any():
        raise ValueError(f"{label} contains non-numeric node indices.")
    nodes = raw.astype(int).to_numpy()
    if np.any(nodes < 0) or np.any(nodes >= n_spots):
        raise ValueError(f"{label} contains node indices outside [0, {n_spots}).")
    return nodes


def _validate_boundary_edges(edges, assignments: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(edges, dtype=int)
    if arr.size == 0:
        return np.empty((0, 2), dtype=int)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{label} must have shape (n_edges, 2).")
    n_spots = assignments.shape[0]
    if np.any(arr < 0) or np.any(arr >= n_spots):
        raise ValueError(f"{label} contains node indices outside [0, {n_spots}).")
    if np.any(arr[:, 0] >= arr[:, 1]):
        raise ValueError(f"{label} must contain unique undirected edges with source_node < target_node.")
    if np.unique(arr, axis=0).shape[0] != arr.shape[0]:
        raise ValueError(f"{label} contains duplicated boundary edges.")
    if np.any(assignments[arr[:, 0]] == assignments[arr[:, 1]]):
        raise ValueError(f"{label} contains edges whose endpoints have the same basin label.")
    return arr


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Advanced GWAS-to-spatial trait pipeline.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    args = parser.parse_args(argv)
    run_pipeline(args.config)


if __name__ == "__main__":
    main()
