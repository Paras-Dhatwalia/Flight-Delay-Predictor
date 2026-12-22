import shutil
import subprocess
import sys

import pytest

from backend.app import model as model_module
from tests.conftest import ARTIFACTS, ROOT

FLIGHT = {"airline": "AA", "origin": "JFK", "destination": "LAX",
          "scheduled_departure": "2026-12-15T14:30:00"}


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_health_and_predict_are_503_without_a_model(client, monkeypatch, tmp_path):
    monkeypatch.setattr(model_module, "_model_instance",
                        model_module.FlightDelayModel(tmp_path))
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=FLIGHT).status_code == 503


@pytest.mark.parametrize("hour", [6, 10, 14, 18, 21])
def test_label_never_contradicts_prediction(client, hour):
    r = client.post("/predict", json={
        **FLIGHT, "scheduled_departure": f"2026-12-15T{hour:02d}:30:00"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["delay_probability"] <= 1
    assert (body["risk_level"] == "Low") == (body["prediction"] == 0)


def test_factors_are_small_probability_changes_that_match_the_prediction(client):
    body = client.post("/predict", json=FLIGHT).json()
    assert len(body["top_factors"]) == 5
    assert all(abs(f["impact"]) < 0.5 for f in body["top_factors"])


def test_unflown_route_still_works(client):
    r = client.post("/predict", json={**FLIGHT, "origin": "MDW", "destination": "HNL"})
    assert r.status_code == 200


def test_holiday_changes_the_model_input():
    from datetime import datetime
    from backend.app.features import request_to_raw_df
    from backend.app.schemas import PredictRequest
    from src.features.pipeline import FeaturePipeline

    def flag(day):
        req = PredictRequest(**{**FLIGHT, "scheduled_departure": datetime(2026, 12, day, 14, 30)})
        return FeaturePipeline()._add_holiday_proximity(request_to_raw_df(req))["is_near_holiday"].iloc[0]

    assert flag(24) == 1
    assert flag(15) == 0


def test_model_loads_from_the_docker_image_layout(tmp_path):
    """Replay the Dockerfile's COPY lines, then load the model from there."""
    if not (ARTIFACTS / "pipeline.pkl").exists():
        pytest.skip("trained artifacts are not available")
    for line in (ROOT / "backend" / "Dockerfile").read_text().splitlines():
        if line.startswith("COPY "):
            _, src, dst = line.split()
            source = ROOT / src
            assert source.exists(), f"{src} is missing from the build context"
            if source.is_dir():
                shutil.copytree(source, tmp_path / dst)
            else:
                shutil.copy(source, tmp_path / dst)
    code = ("from app.model import FlightDelayModel as M; import sys; "
            f"sys.exit(0 if M({str(ARTIFACTS)!r}).is_loaded else 1)")
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
