import pandas as pd
import pytest
from fastapi.testclient import TestClient

from t2p.api.app import create_app
from t2p.api.settings import Settings
from t2p.core.constants import DISCLAIMER


@pytest.fixture()
def client(workspace, tmp_path):
    s = Settings(
        data_dir=workspace.data_dir,
        models_dir=workspace.models_dir,
        db_path=tmp_path / "app.sqlite",
        photos_dir=tmp_path / "photos",
        web_dist=tmp_path / "nope",
    )
    return TestClient(create_app(s))


def _subject(client):
    return client.get("/api/subjects").json()[0]


def test_health_and_subjects(client):
    h = client.get("/api/health").json()
    assert h["model_loaded"] and h["disclaimer"] == DISCLAIMER
    subs = client.get("/api/subjects").json()
    assert len(subs) == 6
    s = subs[0]
    assert s["data_start"] < s["default_as_of"] < s["data_end"]


def test_timeline_and_forecast(client):
    s = _subject(client)
    tl = client.get("/api/timeline", params={"subject_id": s["subject_id"]}).json()
    assert tl["cgm"] and all(p["ts"] <= tl["as_of"] for p in tl["cgm"])
    assert all(p["ts"] > tl["as_of"] for p in tl["actual_future"])
    assert all(m["ts"] <= tl["as_of"] for m in tl["meals"] if m["origin"] == "dataset")
    f = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    assert f["available"], f["reason"]
    assert len(f["p50"]) == len(f["times"]) == 24
    assert all(lo <= m <= hi for lo, m, hi in zip(f["p10"], f["p50"], f["p90"], strict=True))
    assert f["disclaimer"] == DISCLAIMER


def test_forecast_unavailable_without_recent_data(client):
    s = _subject(client)
    before = pd.Timestamp(s["data_start"]) - pd.Timedelta(days=1)
    f = client.post(
        "/api/forecast", json={"subject_id": s["subject_id"], "as_of": before.isoformat()}
    ).json()
    assert f["available"] is False and f["reason"]
    assert f["p50"] == []


def test_unknown_subject_404(client):
    assert client.post("/api/forecast", json={"subject_id": "nope"}).status_code == 404
    assert client.get("/api/timeline", params={"subject_id": "nope"}).status_code == 404


def test_photo_meal_estimate_edit_loop(client, workspace):
    s = _subject(client)
    f0 = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    photo = (workspace.data_dir / "photos" / "meal_00.png").read_bytes()
    r = client.post(
        "/api/meals",
        data={"subject_id": s["subject_id"], "ts": f0["as_of"]},
        files={"photo": ("m.png", photo, "image/png")},
    )
    assert r.status_code == 201
    meal = r.json()
    assert meal["source"] == "estimate" and not meal["confirmed"] and meal["has_photo"]
    est_carbs = meal["estimate"]["carbs_g"]
    assert client.get(f"/api/meals/{meal['meal_id']}/photo").status_code == 200

    f1 = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    assert f1["p50"][8] > f0["p50"][8]

    r = client.patch(f"/api/meals/{meal['meal_id']}", json={"carbs_g": est_carbs + 60})
    edited = r.json()
    assert edited["confirmed"] and edited["source"] == "user"
    assert edited["carbs_g"] == est_carbs + 60
    assert edited["estimate"]["carbs_g"] == est_carbs  # original estimate kept immutable
    f2 = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    assert f2["p50"][8] > f1["p50"][8]

    assert client.delete(f"/api/meals/{meal['meal_id']}").status_code == 204
    assert client.get(f"/api/meals/{meal['meal_id']}/photo").status_code == 404


def test_planned_meal_changes_forecast(client):
    s = _subject(client)
    f0 = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    ts = (pd.Timestamp(f0["as_of"]) + pd.Timedelta(hours=1)).isoformat()
    r = client.post("/api/meals", data={"subject_id": s["subject_id"], "ts": ts, "carbs_g": "90"})
    assert r.status_code == 201 and r.json()["confirmed"]
    f1 = client.post("/api/forecast", json={"subject_id": s["subject_id"]}).json()
    assert f1["p50"][2] == pytest.approx(f0["p50"][2], abs=8)
    assert f1["p50"][12] > f0["p50"][12] + 5
    tl = client.get("/api/timeline", params={"subject_id": s["subject_id"]}).json()
    assert any(m["meal_id"] == r.json()["meal_id"] for m in tl["meals"])


def test_meal_validation(client):
    s = _subject(client)
    base = {"subject_id": s["subject_id"], "ts": s["default_as_of"]}
    assert client.post("/api/meals", data=base).status_code == 422
    r = client.post("/api/meals", data=base, files={"photo": ("x.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 415
    assert client.post("/api/meals", data={**base, "carbs_g": "-5"}).status_code == 422
    assert client.patch("/api/meals/nope", json={"carbs_g": 10}).status_code == 404
