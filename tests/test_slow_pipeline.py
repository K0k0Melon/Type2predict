"""Full-size pipeline run (20 subjects x 28 days). Run with `make test-slow`."""

import pytest

from t2p.data import load_canonical
from t2p.ml.pipeline import train
from t2p.synth import SynthConfig, generate


@pytest.mark.slow
def test_full_pipeline_beats_baselines_with_calibrated_band(tmp_path):
    generate(SynthConfig()).save(str(tmp_path / "syn"))
    res = train(load_canonical(tmp_path / "syn"), tmp_path / "models")
    models = res["models"]
    sel = models[res["selected"]]["test"]["with_future_meals"]
    for base in ("persistence", "profile_blend", "damped_trend"):
        assert sel["mean"]["mae"] < models[base]["test"]["with_future_meals"]["mean"]["mae"]
    assert abs(sel["mean"]["coverage"] - 0.8) < 0.05
    widths = [m["width"] for m in sel["by_horizon"].values()]
    assert widths == sorted(widths), "uncertainty band should widen with horizon"
    cs = res["cold_start"]
    assert cs["ridge_direct_mae"] < cs["persistence_mae"]
