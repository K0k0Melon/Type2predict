import io

from PIL import Image

from t2p.meals import ManualEstimator, StubEstimator, get_estimator
from t2p.synth.photos import render_meal_photo

MEAL = {
    "items": ["rice x1.0", "chicken x1.0"],
    "carbs_g": 45.0,
    "protein_g": 35.0,
    "fat_g": 4.5,
    "fiber_g": 0.6,
    "gi_class": "high",
}


def test_stub_reads_embedded_truth_with_noise():
    img = render_meal_photo(MEAL, seed=1)
    est = StubEstimator().estimate(img)
    assert est is not None
    assert est.items == MEAL["items"]
    assert 20 < est.carbs_g < 100
    assert est.carbs_low_g <= est.carbs_g <= est.carbs_high_g
    assert est.gi_class == "high"
    assert StubEstimator().estimate(img) == est  # deterministic per image


def test_stub_unknown_photo_gives_low_confidence_placeholder():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 200, 10)).save(buf, format="JPEG")
    est = StubEstimator().estimate(buf.getvalue())
    assert est is not None and est.confidence <= 0.2
    assert StubEstimator().estimate(b"not an image") is not None


def test_manual_and_registry():
    assert ManualEstimator().estimate(b"x") is None
    assert get_estimator("stub").name == "stub"
