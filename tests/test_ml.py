import numpy as np

from t2p.ml.conformal import ConformalBands
from t2p.ml.metrics import evaluate
from t2p.ml.models import model_from_dict
from t2p.ml.registry import load_model
from t2p.ml.splits import chronological_split


def test_conformal_coverage_on_iid_data():
    rng = np.random.default_rng(0)
    n, H = 4000, 6
    p50 = rng.uniform(80, 250, (n, H))
    y = p50 + rng.normal(0, 1, (n, H)) * np.arange(5, 5 + 5 * H, 5)
    bands = ConformalBands.fit(y[:2000], p50[:2000], 0.8)
    lo, hi = bands.apply(p50[2000:])
    cov = np.mean((y[2000:] >= lo) & (y[2000:] <= hi), axis=0)
    assert np.all(np.abs(cov - 0.8) < 0.05)
    assert np.all(np.diff(hi - lo) > 0), "bands widen with horizon"


def test_pipeline_selects_better_than_persistence(workspace):
    res = workspace.train_results
    models = res["models"]
    assert res["selected"] == "ridge_direct"
    best = models["ridge_direct"]["test"]["with_future_meals"]["mean"]["mae"]
    assert best < models["persistence"]["test"]["with_future_meals"]["mean"]["mae"]


def test_test_coverage_close_to_target(workspace):
    m = workspace.train_results["models"]["ridge_direct"]["test"]["with_future_meals"]["mean"]
    assert abs(m["coverage"] - 0.8) < 0.07


def test_registry_round_trip(workspace):
    from t2p.ml.pipeline import build_all_features

    loaded = load_model(workspace.models_dir)
    assert loaded.model.kind == "ridge_direct"
    fs = build_all_features(workspace.data)
    rows = np.flatnonzero((chronological_split(fs.meta) == "test") & fs.meta["valid"].to_numpy())
    test = fs.take(rows[:200])
    clone = model_from_dict(loaded.model.to_dict())
    np.testing.assert_allclose(loaded.model.predict(test), clone.predict(test))
    m = evaluate(test.Y, loaded.model.predict(test))
    assert m["mean"]["mae"] < 40


def test_metrics_ignore_missing_targets():
    y = np.array([[100.0, np.nan], [150.0, 200.0]])
    p = np.array([[110.0, 0.0], [150.0, 190.0]])
    m = evaluate(y, p)
    assert m["per_horizon"]["15"]["mae"] == 5
    assert m["per_horizon"]["30"]["mae"] == 10
