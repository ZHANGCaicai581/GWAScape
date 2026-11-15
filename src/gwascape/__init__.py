"""GWAScape: multiscale mapping of trait-associated expression programs."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gwascape")
except PackageNotFoundError:
    __version__ = "0.1.0.dev0"


def run(config):
    """Run one section from a YAML path or PipelineConfig; save results to disk."""
    from gwas2spatial_v2.pipeline import run_pipeline
    from gwas2spatial_v2.config import load_config
    from .validation import validate_config

    cfg = load_config(config) if isinstance(config, (str, bytes)) or hasattr(config, "__fspath__") else config
    validate_config(cfg)
    return run_pipeline(cfg)


__all__ = ["__version__", "run"]
