from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import yaml


def _as_path(base_dir: Path, value: str | None) -> Optional[Path]:
    if value is None:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _as_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x) for x in value]
    if isinstance(value, str):
        return [x.strip() for x in value.split(",") if x.strip()]
    raise ValueError(f"Expected a list or string, got: {type(value)!r}")


def _as_int_list(value: Any) -> List[int]:
    if value is None:
        return []
    if isinstance(value, list):
        return [int(x) for x in value]
    if isinstance(value, str):
        return [int(x.strip()) for x in value.split(",") if x.strip()]
    raise ValueError(f"Expected a list or string, got: {type(value)!r}")


@dataclass
class ImageFeatureConfig:
    enabled: bool = False
    obsm_key: Optional[str] = None
    csv_path: Optional[Path] = None
    barcode_column: str = "barcode"
    feature_prefix: str = "img_"


@dataclass
class InputConfig:
    adata: Path
    spatial_key: str = "spatial"
    expression_layer: Optional[str] = None
    gene_name_column: Optional[str] = None
    normalize_expression: bool = True
    image_features: ImageFeatureConfig = field(default_factory=ImageFeatureConfig)


@dataclass
class TraitSpec:
    name: str
    magma_csv: Path
    gene_col: str
    score_col: str
    p_col: Optional[str] = None
    unsigned_weight_mode: str = "neg_log10_p"
    enabled: bool = True
    top_n: Optional[int] = None
    min_overlap: int = 10
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphWeights:
    spatial: float = 0.5
    expression: float = 0.5
    image: float = 0.0

    def normalized(self) -> Dict[str, float]:
        weights = {
            "spatial": max(0.0, float(self.spatial)),
            "expression": max(0.0, float(self.expression)),
            "image": max(0.0, float(self.image)),
        }
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("At least one graph weight must be positive.")
        return {k: v / total for k, v in weights.items()}


@dataclass
class GraphConfig:
    spatial_k: int = 8
    expression_k: int = 12
    image_k: int = 12
    expression_hvg: int = 2000
    expression_pca_dim: int = 20
    exclude_trait_genes_from_expression: bool = True
    min_expression_genes_after_exclusion: int = 500
    spatial_length_scale: Optional[float] = None
    expression_length_scale: Optional[float] = None
    image_length_scale: Optional[float] = None
    add_self_loops: bool = True
    weights: GraphWeights = field(default_factory=GraphWeights)


@dataclass
class NullModelConfig:
    n_samples: int = 5000
    n_bins: int = 10
    seed: int = 0
    min_controls_per_set: int = 10
    feature_match_k: int = 100
    match_trait_correlation: bool = True
    match_on: List[str] = field(
        default_factory=lambda: [
            "log_mean_expr",
            "det_rate",
            "variance",
            "moran_i",
            "moran_i_fused",
            "laplacian_energy_fused",
        ]
    )
    extra_var_columns: List[str] = field(default_factory=list)


@dataclass
class FieldConfig:
    scales: List[int] = field(default_factory=lambda: [0, 1, 2, 4, 8, 16])
    positive_clip: bool = False
    use_signed_scores: bool = False
    use_unsigned_scores: bool = True
    winsor_q_low: float = 0.01
    winsor_q_high: float = 0.99
    fdr: float = 0.05
    control_mode: str = "contrast"
    zscore_genes: bool = True
    test_directions: str = "both"
    loo_null_standardization: bool = True
    score_adjustment_covariates: List[str] = field(default_factory=list)


@dataclass
class TopologyConfig:
    enabled: bool = True
    signal_for_topology: str = "z_value"
    lam: float = 0.05
    tie_seed: int = 0
    prominence_quantile: float = 0.9
    prominence_absolute: Optional[float] = None
    spacing_hops: Optional[int] = 5
    core_q: float = 0.1


@dataclass
class RegionConfig:
    annotation_columns: List[str] = field(default_factory=list)
    min_region_size: int = 10
    save_spot_memberships: bool = False
    basin_inference_mode: str = "exploratory"
    cross_scale_region_correction: bool = True


@dataclass
class CrossTraitConfig:
    enabled: bool = True
    method: str = "svd"
    n_components: int = 4
    region_types: List[str] = field(default_factory=lambda: ["annotation"])
    matrix_value: str = "mean_z"
    min_regions: int = 5
    annotation_scale_policy: str = "cross_scale"
    predefined_scale: Optional[int] = None
    row_standardize: bool = True


@dataclass
class AttributionConfig:
    enabled: bool = True
    top_regions_per_trait: int = 5
    top_genes_per_region: int = 25
    region_types: List[str] = field(default_factory=lambda: ["basin", "annotation"])


@dataclass
class PipelineConfig:
    config_path: Path
    sample_name: str
    output_dir: Path
    overwrite: bool = False
    dry_run: bool = False
    random_seed: int = 0
    inputs: InputConfig | None = None
    traits: List[TraitSpec] = field(default_factory=list)
    graph: GraphConfig = field(default_factory=GraphConfig)
    null_model: NullModelConfig = field(default_factory=NullModelConfig)
    trait_field: FieldConfig = field(default_factory=FieldConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    regions: RegionConfig = field(default_factory=RegionConfig)
    cross_trait: CrossTraitConfig = field(default_factory=CrossTraitConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)


def _require_existing_file(path: Path, label: str) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def _read_mapping(raw: Mapping[str, Any] | None) -> Dict[str, Any]:
    return dict(raw or {})


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).expanduser().resolve()
    _require_existing_file(config_path, "config")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config must be a YAML mapping.")

    base_dir = config_path.parent
    pipeline = _read_mapping(raw.get("pipeline"))
    inputs_raw = _read_mapping(raw.get("inputs"))
    graph_raw = _read_mapping(raw.get("graph"))
    null_raw = _read_mapping(raw.get("null_model"))
    field_raw = _read_mapping(raw.get("field"))
    topo_raw = _read_mapping(raw.get("topology"))
    region_raw = _read_mapping(raw.get("regions"))
    cross_raw = _read_mapping(raw.get("cross_trait"))
    attribution_raw = _read_mapping(raw.get("attribution"))
    traits_raw = list(raw.get("traits", []))

    if not traits_raw:
        raise ValueError("Config must define at least one trait under 'traits'.")

    sample_name = str(pipeline["sample_name"])
    output_dir = _as_path(base_dir, str(pipeline.get("output_dir", "./advanced_runs")))
    assert output_dir is not None

    image_raw = _read_mapping(inputs_raw.get("image_features"))
    image_cfg = ImageFeatureConfig(
        enabled=bool(image_raw.get("enabled", False)),
        obsm_key=image_raw.get("obsm_key"),
        csv_path=_as_path(base_dir, image_raw.get("csv_path")),
        barcode_column=str(image_raw.get("barcode_column", "barcode")),
        feature_prefix=str(image_raw.get("feature_prefix", "img_")),
    )
    if image_cfg.enabled and image_cfg.obsm_key is None and image_cfg.csv_path is None:
        raise ValueError(
            "Image features are enabled but neither inputs.image_features.obsm_key nor csv_path was provided."
        )
    if image_cfg.csv_path is not None:
        _require_existing_file(image_cfg.csv_path, "image feature CSV")

    adata_path = _as_path(base_dir, str(inputs_raw["adata"]))
    assert adata_path is not None
    _require_existing_file(adata_path, "AnnData")
    input_cfg = InputConfig(
        adata=adata_path,
        spatial_key=str(inputs_raw.get("spatial_key", "spatial")),
        expression_layer=inputs_raw.get("expression_layer"),
        gene_name_column=inputs_raw.get("gene_name_column"),
        normalize_expression=bool(inputs_raw.get("normalize_expression", True)),
        image_features=image_cfg,
    )

    traits: List[TraitSpec] = []
    for entry in traits_raw:
        if not isinstance(entry, dict):
            raise ValueError("Each trait must be a mapping.")
        if not entry.get("enabled", True):
            continue
        if "name" not in entry:
            raise ValueError("Each enabled trait must define 'name'.")
        magma_value = entry.get("magma_csv", entry.get("gwas"))
        if magma_value is None:
            raise ValueError(
                f"Trait {entry['name']!r} must define 'magma_csv' or 'gwas'."
            )
        magma_path = _as_path(base_dir, str(magma_value))
        assert magma_path is not None
        _require_existing_file(magma_path, f"MAGMA table for trait={entry['name']}")
        traits.append(
            TraitSpec(
                name=str(entry["name"]),
                magma_csv=magma_path,
                gene_col=str(entry.get("gene_col", "symbol")),
                score_col=str(entry.get("score_col", "zstat")),
                p_col=entry.get("p_col"),
                unsigned_weight_mode=str(entry.get("unsigned_weight_mode", "neg_log10_p")),
                enabled=True,
                top_n=int(entry["top_n"]) if entry.get("top_n") is not None else None,
                min_overlap=int(entry.get("min_overlap", 10)),
                metadata={
                    k: v
                    for k, v in entry.items()
                    if k
                    not in {
                        "name",
                        "magma_csv",
                        "gwas",
                        "gene_col",
                        "score_col",
                        "p_col",
                        "unsigned_weight_mode",
                        "enabled",
                        "top_n",
                        "min_overlap",
                    }
                },
            )
        )
    if not traits:
        raise ValueError("No enabled traits were found in config.")

    weights_raw = _read_mapping(graph_raw.get("weights"))
    graph_cfg = GraphConfig(
        spatial_k=int(graph_raw.get("spatial_k", 8)),
        expression_k=int(graph_raw.get("expression_k", 12)),
        image_k=int(graph_raw.get("image_k", 12)),
        expression_hvg=int(graph_raw.get("expression_hvg", 2000)),
        expression_pca_dim=int(graph_raw.get("expression_pca_dim", 20)),
        exclude_trait_genes_from_expression=bool(
            graph_raw.get("exclude_trait_genes_from_expression", True)
        ),
        min_expression_genes_after_exclusion=int(
            graph_raw.get("min_expression_genes_after_exclusion", 500)
        ),
        spatial_length_scale=(
            float(graph_raw["spatial_length_scale"])
            if graph_raw.get("spatial_length_scale") is not None
            else None
        ),
        expression_length_scale=(
            float(graph_raw["expression_length_scale"])
            if graph_raw.get("expression_length_scale") is not None
            else None
        ),
        image_length_scale=(
            float(graph_raw["image_length_scale"])
            if graph_raw.get("image_length_scale") is not None
            else None
        ),
        add_self_loops=bool(graph_raw.get("add_self_loops", True)),
        weights=GraphWeights(
            spatial=float(weights_raw.get("spatial", 0.5)),
            expression=float(weights_raw.get("expression", 0.5)),
            image=float(weights_raw.get("image", 0.0)),
        ),
    )

    null_cfg = NullModelConfig(
        n_samples=int(null_raw.get("n_samples", 5000)),
        n_bins=int(null_raw.get("n_bins", 10)),
        seed=int(null_raw.get("seed", pipeline.get("random_seed", 0))),
        min_controls_per_set=int(null_raw.get("min_controls_per_set", 10)),
        feature_match_k=int(null_raw.get("feature_match_k", 100)),
        match_trait_correlation=bool(null_raw.get("match_trait_correlation", True)),
        match_on=_as_str_list(
            null_raw.get(
                "match_on",
                [
                    "log_mean_expr",
                    "det_rate",
                    "variance",
                    "moran_i",
                    "moran_i_fused",
                    "laplacian_energy_fused",
                ],
            )
        ),
        extra_var_columns=_as_str_list(null_raw.get("extra_var_columns", [])),
    )
    field_cfg = FieldConfig(
        scales=_as_int_list(field_raw.get("scales", [0, 1, 2, 4, 8, 16])),
        positive_clip=bool(field_raw.get("positive_clip", False)),
        use_signed_scores=bool(field_raw.get("use_signed_scores", False)),
        use_unsigned_scores=bool(field_raw.get("use_unsigned_scores", True)),
        winsor_q_low=float(field_raw.get("winsor_q_low", 0.01)),
        winsor_q_high=float(field_raw.get("winsor_q_high", 0.99)),
        fdr=float(field_raw.get("fdr", 0.05)),
        control_mode=str(field_raw.get("control_mode", "contrast")),
        zscore_genes=bool(field_raw.get("zscore_genes", True)),
        test_directions=str(field_raw.get("test_directions", "both")).lower(),
        loo_null_standardization=bool(field_raw.get("loo_null_standardization", True)),
        score_adjustment_covariates=_as_str_list(
            field_raw.get("score_adjustment_covariates", [])
        ),
    )
    if field_cfg.test_directions not in {"positive", "negative", "both"}:
        raise ValueError("field.test_directions must be one of: positive, negative, both.")
    topo_cfg = TopologyConfig(
        enabled=bool(topo_raw.get("enabled", True)),
        signal_for_topology=str(topo_raw.get("signal_for_topology", "z_value")),
        lam=float(topo_raw.get("lam", 0.05)),
        tie_seed=int(topo_raw.get("tie_seed", pipeline.get("random_seed", 0))),
        prominence_quantile=float(topo_raw.get("prominence_quantile", 0.9)),
        prominence_absolute=(
            float(topo_raw["prominence_absolute"])
            if topo_raw.get("prominence_absolute") is not None
            else None
        ),
        spacing_hops=(
            int(topo_raw["spacing_hops"]) if topo_raw.get("spacing_hops") is not None else None
        ),
        core_q=float(topo_raw.get("core_q", 0.1)),
    )
    topo_signal = topo_cfg.signal_for_topology.lower()
    if topo_signal not in {"observed", "contrast", "z_value"}:
        raise ValueError(
            "topology.signal_for_topology must be one of: observed, contrast, z_value."
        )
    topo_cfg.signal_for_topology = topo_signal
    region_cfg = RegionConfig(
        annotation_columns=_as_str_list(region_raw.get("annotation_columns")),
        min_region_size=int(region_raw.get("min_region_size", 10)),
        save_spot_memberships=bool(region_raw.get("save_spot_memberships", False)),
        basin_inference_mode=str(region_raw.get("basin_inference_mode", "exploratory")).lower(),
        cross_scale_region_correction=bool(
            region_raw.get("cross_scale_region_correction", True)
        ),
    )
    if region_cfg.basin_inference_mode not in {"exploratory", "confirmatory"}:
        raise ValueError("regions.basin_inference_mode must be exploratory or confirmatory.")
    cross_cfg = CrossTraitConfig(
        enabled=bool(cross_raw.get("enabled", True)),
        method=str(cross_raw.get("method", "svd")),
        n_components=int(cross_raw.get("n_components", 4)),
        region_types=_as_str_list(cross_raw.get("region_types", ["annotation"])),
        matrix_value=str(cross_raw.get("matrix_value", "mean_z")),
        min_regions=int(cross_raw.get("min_regions", 5)),
        annotation_scale_policy=str(
            cross_raw.get("annotation_scale_policy", "cross_scale")
        ).lower(),
        predefined_scale=(
            int(cross_raw["predefined_scale"])
            if cross_raw.get("predefined_scale") is not None
            else None
        ),
        row_standardize=bool(cross_raw.get("row_standardize", True)),
    )
    if cross_cfg.annotation_scale_policy not in {"cross_scale", "all", "predefined"}:
        raise ValueError(
            "cross_trait.annotation_scale_policy must be one of: cross_scale, all, predefined."
        )
    if cross_cfg.annotation_scale_policy == "predefined" and cross_cfg.predefined_scale is None:
        raise ValueError(
            "cross_trait.predefined_scale must be set when annotation_scale_policy is predefined."
        )
    attrib_cfg = AttributionConfig(
        enabled=bool(attribution_raw.get("enabled", True)),
        top_regions_per_trait=int(attribution_raw.get("top_regions_per_trait", 5)),
        top_genes_per_region=int(attribution_raw.get("top_genes_per_region", 25)),
        region_types=_as_str_list(attribution_raw.get("region_types", ["basin", "annotation"])),
    )

    return PipelineConfig(
        config_path=config_path,
        sample_name=sample_name,
        output_dir=output_dir,
        overwrite=bool(pipeline.get("overwrite", False)),
        dry_run=bool(pipeline.get("dry_run", False)),
        random_seed=int(pipeline.get("random_seed", 0)),
        inputs=input_cfg,
        traits=traits,
        graph=graph_cfg,
        null_model=null_cfg,
        trait_field=field_cfg,
        topology=topo_cfg,
        regions=region_cfg,
        cross_trait=cross_cfg,
        attribution=attrib_cfg,
    )
