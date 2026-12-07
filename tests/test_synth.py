import numpy as np
import pandas as pd

from t2p.core.schemas import validate_table
from t2p.synth import SynthConfig, generate

from .conftest import SMALL


def test_deterministic(small_synth):
    again = generate(SMALL)
    for name in ("cgm", "meals", "activity", "meds"):
        pd.testing.assert_frame_equal(getattr(small_synth, name), getattr(again, name))


def test_different_seed_differs(small_synth):
    other = generate(SynthConfig(n_subjects=SMALL.n_subjects, days=SMALL.days, seed=SMALL.seed + 1))
    assert not small_synth.cgm["glucose_mgdl"].equals(other.cgm["glucose_mgdl"])


def test_schemas_validate(small_synth):
    for kind in ("subjects", "cgm", "meals", "activity", "meds"):
        validate_table(getattr(small_synth, kind), kind)


def test_plausible_t2d_statistics(small_synth):
    g = small_synth.cgm["glucose_mgdl"]
    assert 120 < g.mean() < 200
    tir = ((g >= 70) & (g <= 180)).mean()
    assert 0.4 < tir < 0.95
    assert g.between(40, 400).all()
    # Readings every 15 min with realistic dropouts.
    expected = SMALL.n_subjects * SMALL.days * 96
    assert 0.85 < len(g) / expected < 0.99
    steps_per_day = small_synth.activity.groupby("subject_id")["steps"].sum() / SMALL.days
    assert steps_per_day.between(2000, 20000).all()
    assert (~small_synth.activity["wear_flag"]).any(), "should include not-worn periods"


def test_meal_log_is_noisy_and_partial(small_synth):
    truth, logged = small_synth.truth_meals, small_synth.meals
    assert len(logged) < len(truth)
    merged = logged.merge(truth[["meal_id", "carbs_g"]], on="meal_id", suffixes=("", "_true"))
    ratio = merged["carbs_g"] / merged["carbs_g_true"]
    assert ratio.std() > 0.05
    assert (merged["carbs_low_g"] <= merged["carbs_g"]).all()
    assert (merged["carbs_high_g"] >= merged["carbs_g"]).all()
    unconf = ~merged["confirmed"]
    assert np.log(ratio[unconf]).std() > np.log(ratio[~unconf]).std()
