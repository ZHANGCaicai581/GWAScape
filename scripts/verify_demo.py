"""Verify exported tutorial artifacts without relying on internal functions."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def verify(root):
    root = Path(root)
    fields = root / "traits/TOY/unsigned/fields"
    spots = pd.read_csv(fields / "best_scale_per_spot.csv")
    assert len(spots) == 144 and spots.barcode.is_unique
    assert set(spots.best_scale) <= {0, 1, 2, 4}
    for col in ["best_p", "best_q", "best_p_neg", "best_q_neg"]:
        assert np.isfinite(spots[col]).all() and spots[col].between(0, 1).all(), col
    assert np.isfinite(spots.best_z).all()
    regions = pd.read_csv(root / "traits/TOY/unsigned/regions/region_summary.csv")
    cross = regions.query("region_type == 'annotation' and scale_corrected == 1")
    assert set(cross.region_label) == {"left", "right"}
    assert cross.region_p_cross_scale_pos.between(0, 1).all()
    assert cross.region_q_cross_scale_pos.between(0, 1).all()
    metadata = json.loads((root / "run_metadata.json").read_text())
    assert "gwascape" in metadata["versions"]
    assert (root / "config.original.yaml").is_file()
    plots = list(root.rglob("*.png"))
    assert plots and all(p.stat().st_size > 100 for p in plots)
    print(f"Verified: {len(spots)} observations, {len(cross)} annotation regions, {len(plots)} PNGs.")


if __name__ == "__main__":
    verify(sys.argv[1])
