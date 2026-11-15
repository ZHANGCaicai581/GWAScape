"""User-facing checks; not a test of statistical calibration."""
import re


def validate_config(cfg):
    for label, name in [("sample_name", cfg.sample_name)] + [("trait name", t.name) for t in cfg.traits]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"{label} must start with a letter or digit and use only letters, digits, _, - or .")
    if len({t.name for t in cfg.traits}) != len(cfg.traits):
        raise ValueError("Trait names must be unique within a configuration.")
    scales = cfg.trait_field.scales
    if not scales or min(scales) < 0 or len(scales) != len(set(scales)):
        raise ValueError("field.scales must be a nonempty list of distinct nonnegative integers.")
    if cfg.null_model.n_samples < 3:
        raise ValueError("Use at least 3 control sets; more are needed for scientific inference.")
    if not 0 < cfg.trait_field.fdr < 1:
        raise ValueError("field.fdr must lie strictly between 0 and 1.")
    if not 0 <= cfg.trait_field.winsor_q_low < cfg.trait_field.winsor_q_high <= 1:
        raise ValueError("Winsorization quantiles must satisfy 0 <= low < high <= 1.")
    if not (cfg.trait_field.use_unsigned_scores or cfg.trait_field.use_signed_scores):
        raise ValueError("Enable at least one field score view.")
    if any(t.min_overlap < 1 or (t.top_n is not None and t.top_n < 1) for t in cfg.traits):
        raise ValueError("Trait min_overlap and top_n must be positive.")
    weights = cfg.graph.weights
    if min(weights.spatial, weights.expression, weights.image) < 0 or sum((weights.spatial, weights.expression, weights.image)) <= 0:
        raise ValueError("Graph weights must be nonnegative with at least one positive value.")
    if weights.image > 0 and not cfg.inputs.image_features.enabled:
        raise ValueError("Set graph.weights.image to 0 when image features are disabled.")


def check_inputs(config):
    import numpy as np
    import pandas as pd
    from gwas2spatial_v2.config import load_config
    from gwas2spatial_v2.io_utils import load_sample_data
    from gwas2spatial_v2.trait_prior import _derive_unsigned_weights, _resolve_p_column

    cfg = load_config(config)
    validate_config(cfg)
    sample = load_sample_data(cfg.inputs)
    genes = {str(g).upper() for g in sample.gene_names}
    missing = [c for c in cfg.regions.annotation_columns + cfg.trait_field.score_adjustment_covariates
               if c not in sample.adata.obs]
    if missing:
        raise ValueError(f"Requested annotation/covariate columns are absent from adata.obs: {missing}")
    messages, traits = [], []
    if cfg.null_model.n_samples < 1000:
        messages.append("Fewer than 1,000 controls: limited Monte Carlo resolution; use for debugging only.")
    if cfg.trait_field.use_signed_scores:
        messages.append("MAGMA Z statistics are not signed disease effects; use the unsigned view for MAGMA.")
    for trait in cfg.traits:
        table = pd.read_csv(trait.magma_csv)
        needed = [trait.gene_col, trait.score_col] + ([trait.p_col] if trait.p_col else [])
        absent = [c for c in needed if c not in table]
        if absent:
            raise ValueError(f"{trait.name}: association CSV is missing columns {absent}.")
        if table[trait.gene_col].isna().any() or table[trait.gene_col].astype(str).str.strip().eq("").any():
            raise ValueError(f"{trait.name}: remove rows with missing or empty gene identifiers.")
        score = pd.to_numeric(table[trait.score_col], errors="coerce")
        table = table.loc[np.isfinite(score)].copy()
        p_col = _resolve_p_column(table, trait)
        p = pd.to_numeric(table[p_col], errors="coerce").to_numpy() if p_col else np.full(len(table), np.nan)
        if trait.unsigned_weight_mode == "neg_log10_p" and np.any(np.isfinite(p) & ((p < 0) | (p > 1))):
            raise ValueError(f"{trait.name}: P values must be between 0 and 1.")
        if trait.unsigned_weight_mode == "neg_log10_p" and np.isfinite(p).any() and not np.isfinite(p).all():
            raise ValueError(f"{trait.name}: P values are partly missing. Supply complete P values or use abs_score explicitly.")
        table["_weight"] = _derive_unsigned_weights(pd.to_numeric(table[trait.score_col]).to_numpy(), p, trait.unsigned_weight_mode)
        table["_gene"] = table[trait.gene_col].astype(str).str.upper()
        table = table.sort_values("_weight", ascending=False).drop_duplicates("_gene")
        if trait.top_n is not None:
            table = table.iloc[:trait.top_n]
        overlap = len(set(table["_gene"]) & genes)
        if overlap < trait.min_overlap:
            raise ValueError(f"{trait.name}: {overlap} genes overlap after top_n selection; need {trait.min_overlap}.")
        pool = len(genes) - overlap
        if pool < max(overlap, cfg.null_model.min_controls_per_set):
            raise ValueError(f"{trait.name}: only {pool} non-trait genes for {overlap} trait genes; matched controls cannot be formed.")
        traits.append({"trait": trait.name, "retained_genes": overlap, "non_trait_pool": pool})
    messages.append("Input checks do not establish calibration. See docs/limitations.md before interpreting P or q values.")
    return {"status": "passed", "n_observations": sample.adata.n_obs, "n_genes": sample.adata.n_vars,
            "traits": traits, "scales": cfg.trait_field.scales, "controls": cfg.null_model.n_samples,
            "minimum_empirical_p": 1 / (cfg.null_model.n_samples + 1),
            "one_control_matrix_gib": 8 * cfg.null_model.n_samples * sample.adata.n_obs / 1024**3,
            "memory_note": "The CLI retains several control matrices across scales; this is not peak RAM.",
            "result_directory": str(cfg.output_dir / cfg.sample_name), "notes": messages}
