from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml

from gwascape import __version__, run
from gwascape.cli import main
from gwascape.demo import make_demo
from gwascape.validation import check_inputs, validate_config
from gwas2spatial_v2.config import load_config
from gwas2spatial_v2.io_utils import load_sample_data


@pytest.fixture
def demo(tmp_path):
    return make_demo(tmp_path / "demo")


def test_check_reports_overlap_without_creating_results(demo):
    report = check_inputs(demo)
    assert report["status"] == "passed"
    assert report["n_observations"] == 144
    assert report["traits"][0]["retained_genes"] == 16
    assert report["minimum_empirical_p"] == 0.01
    assert not (demo.parent / "results").exists()


def test_demo_refuses_overwrite(demo):
    before = (demo.parent / "toy.h5ad").read_bytes()
    with pytest.raises(FileExistsError, match="not empty"):
        make_demo(demo.parent)
    assert (demo.parent / "toy.h5ad").read_bytes() == before


def test_pipeline_refuses_existing_results_before_writing(demo):
    root = demo.parent / "results" / "toy"
    root.mkdir(parents=True)
    marker = root / "keep.txt"
    marker.write_text("existing result")
    with pytest.raises(FileExistsError, match="Results already exist"):
        run(demo)
    assert marker.read_text() == "existing result"
    assert sorted(p.name for p in root.iterdir()) == ["keep.txt"]


@pytest.mark.parametrize("kind", ["observations", "genes", "coordinates", "expression"])
def test_loader_rejects_ambiguous_or_nonfinite_inputs(demo, kind):
    cfg = load_config(demo)
    data = ad.read_h5ad(cfg.inputs.adata)
    if kind == "observations":
        data.obs_names = ["same"] * data.n_obs
    elif kind == "genes":
        data.var_names = ["gene"] * data.n_vars
    elif kind == "coordinates":
        data.obsm["spatial"][0, 0] = np.nan
    else:
        data.X.data[0] = -1
    data.write_h5ad(cfg.inputs.adata)
    with pytest.raises(ValueError):
        load_sample_data(cfg.inputs)


@pytest.mark.parametrize("key,value", [("sample_name", "../escape"), ("scales", [-1, 0]), ("controls", 1)])
def test_rejects_invalid_configuration(demo, key, value):
    cfg = load_config(demo)
    if key == "sample_name":
        cfg.sample_name = value
    elif key == "scales":
        cfg.trait_field.scales = value
    else:
        cfg.null_model.n_samples = value
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_rank_truncation_precedes_panel_intersection(demo):
    config = yaml.safe_load(demo.read_text())
    table_path = demo.parent / "trait.csv"
    table = pd.read_csv(table_path)
    table.loc[0, "SYMBOL"] = "NOT_MEASURED"
    table.to_csv(table_path, index=False)
    config["traits"][0].update(top_n=10, min_overlap=10)
    demo.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="9 genes overlap"):
        check_inputs(demo)


def test_missing_annotation_is_reported(demo):
    config = yaml.safe_load(demo.read_text())
    config["regions"]["annotation_columns"] = ["not_a_column"]
    demo.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="absent"):
        check_inputs(demo)


def test_version_and_legacy_cli(capsys, monkeypatch):
    with pytest.raises(SystemExit) as result:
        main(["--version"])
    assert result.value.code == 0
    assert __version__ in capsys.readouterr().out
    calls = []
    monkeypatch.setattr("gwascape.run", lambda config: calls.append(config))
    main(["--config", "analysis.yaml"])
    assert calls == ["analysis.yaml"]


def test_resolved_snapshot_retains_original_relative_paths(demo, monkeypatch):
    from gwascape.provenance import write_config_snapshot
    config = yaml.safe_load(demo.read_text())
    config["inputs"]["adata"] = "toy.h5ad"
    config["traits"][0]["magma_csv"] = "trait.csv"
    demo.write_text(yaml.safe_dump(config))
    cfg = load_config(demo)
    output = demo.parent / "snapshot"
    output.mkdir()
    write_config_snapshot(output, cfg)
    assert (output / "config.original.yaml").read_text() == demo.read_text()
    reloaded = load_config(output / "config.snapshot.yaml")
    assert reloaded.inputs.adata == cfg.inputs.adata
    assert reloaded.traits[0].magma_csv == cfg.traits[0].magma_csv


@pytest.mark.parametrize("p", [[0.01, np.nan], [0.01, -0.1], [0.01, 1.5]])
def test_invalid_p_values_cannot_silently_produce_gene_weights(p):
    from gwas2spatial_v2.trait_prior import _derive_unsigned_weights
    with pytest.raises(ValueError, match="P values"):
        _derive_unsigned_weights(np.array([2.0, 1.0]), np.array(p), "neg_log10_p")
    np.testing.assert_array_equal(
        _derive_unsigned_weights(np.array([2.0, -1.0]), np.array(p), "abs_score"), [2.0, 1.0]
    )
