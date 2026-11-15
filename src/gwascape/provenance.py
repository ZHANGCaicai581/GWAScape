"""Record software versions and the original configuration for each run."""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import version


def write_config_snapshot(root, cfg):
    import yaml

    original = cfg.config_path.read_text(encoding="utf-8")
    (root / "config.original.yaml").write_text(original, encoding="utf-8")
    resolved = yaml.safe_load(original)
    resolved["pipeline"]["output_dir"] = str(cfg.output_dir)
    resolved["inputs"]["adata"] = str(cfg.inputs.adata)
    if cfg.inputs.image_features.csv_path is not None:
        resolved["inputs"]["image_features"]["csv_path"] = str(cfg.inputs.image_features.csv_path)
    for trait in resolved["traits"]:
        for key in ("magma_csv", "gwas"):
            if trait.get(key):
                from pathlib import Path
                path = Path(trait[key]).expanduser()
                trait[key] = str(path.resolve() if path.is_absolute() else (cfg.config_path.parent / path).resolve())
    (root / "config.snapshot.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")


def write_run_metadata(root, cfg):
    packages = ["gwascape", "numpy", "scipy", "pandas", "anndata", "scanpy",
                "scikit-learn", "numba", "matplotlib", "PyYAML"]
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": {name: version(name) for name in packages},
        "config_sha256": hashlib.sha256(cfg.config_path.read_bytes()).hexdigest(),
        "config_path": str(cfg.config_path),
        "input_paths": {"expression": str(cfg.inputs.adata),
                        "traits": {t.name: str(t.magma_csv) for t in cfg.traits}},
        "random_seed": cfg.random_seed,
        "null_seed": cfg.null_model.seed,
        "scope": "Software provenance; input paths are recorded, input file contents are not hashed.",
    }
    (root / "run_metadata.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
