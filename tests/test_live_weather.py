import json

import pandas as pd
import pytest

from src.weather import live as live_module
from src.weather.live import LiveForecast
from tests.conftest import ARTIFACTS, ROOT

TEXT = (ROOT / "tests" / "data" / "nbs_20261221.txt").read_text()
ISSUED = pd.Timestamp("2026-12-21 12:00")


@pytest.fixture
def clock(monkeypatch):
    """Control both the wall clock and the retry timer."""
    state = {"now": pd.Timestamp("2026-12-21 14:00"), "tick": 0.0}

    class FakeTimestamp(pd.Timestamp):
        @classmethod
        def now(cls, tz=None):
            return state["now"].tz_localize("UTC")

    monkeypatch.setattr(live_module.pd, "Timestamp", FakeTimestamp)
    monkeypatch.setattr(live_module.time, "monotonic", lambda: state["tick"])
    return state


def test_uses_the_newest_published_run_and_caches_it(clock):
    calls = []

    def fetch(run, timeout):
        calls.append(run)
        return TEXT if run == ISSUED else None

    clock["now"] = pd.Timestamp("2026-12-21 18:30")  # the 18:00 run isn't out yet
    lf = LiveForecast(fetch)
    assert lf.get()[1] == ISSUED
    lf.get()
    assert calls == [pd.Timestamp("2026-12-21 18:00"), ISSUED]


def test_outage_returns_none_then_recovers(clock):
    down = [True]

    def fetch(run, timeout):
        if down[0]:
            raise ConnectionError("NOAA is unreachable")
        return TEXT if run == ISSUED else None

    lf = LiveForecast(fetch)
    assert lf.get() is None
    down[0] = False
    assert lf.get() is None  # doesn't hammer NOAA on every request
    clock["tick"] += live_module.CHECK_EVERY + 1
    assert lf.get()[1] == ISSUED


def test_old_forecast_is_dropped(clock):
    lf = LiveForecast(lambda run, timeout: TEXT if run == ISSUED else None)
    assert lf.get() is not None
    clock["now"] += pd.Timedelta(hours=40)
    clock["tick"] += live_module.CHECK_EVERY + 1
    assert lf.get() is None


@pytest.fixture
def stormy_client(client, clock, monkeypatch):
    from backend.app import model as model_module

    weather = model_module.get_model().weather
    if weather is None:
        pytest.skip("no weather model has been trained")
    monkeypatch.setattr(weather, "live", LiveForecast(
        lambda run, timeout: TEXT if run == ISSUED else None))
    return client


def ask(client, when, origin="LAX", dest="JFK"):
    r = client.post("/predict", json={"airline": "DL", "origin": origin, "destination": dest,
                                      "scheduled_departure": when})
    assert r.status_code == 200
    return r.json()


def test_forecast_is_used_and_reported(stormy_client):
    body = ask(stormy_client, "2026-12-23T22:00:00")  # lands at JFK about 11:00 UTC on the 24th
    assert body["forecast"]["issued"] == "2026-12-21T12:00Z"
    assert body["forecast"]["dest"]["gust_kt"] == 43
    params = json.loads((ARTIFACTS / "params.json").read_text())
    assert body["threshold_used"] == params["weather"]["threshold"]
    assert (body["risk_level"] == "Low") == (body["prediction"] == 0)


@pytest.mark.parametrize("when,origin,why", [
    ("2026-12-26T12:00:00", "LAX", "too_far_ahead"),
    ("2026-12-24T04:00:00", "LAX", "too_far_ahead"),  # leaves in reach, lands beyond it
    ("2026-12-22T12:00:00", "BOS", "not_covered"),    # airport missing from this bulletin
])
def test_falls_back_to_history_when_not_covered(stormy_client, when, origin, why):
    body = ask(stormy_client, when, origin)
    assert body["forecast"] is None
    assert (body["forecast_status"], body["model_used"]) == (why, "history")
    params = json.loads((ARTIFACTS / "params.json").read_text())
    assert body["threshold_used"] == params["threshold"]


def test_departure_times_never_mix_the_two_models(stormy_client):
    """On the last forecast day, early hours have a forecast and late ones don't."""
    def times(when):
        flight = {"airline": "DL", "origin": "JFK", "destination": "ATL", "scheduled_departure": when}
        main = stormy_client.post("/predict", json=flight).json()
        day = stormy_client.post("/departure-times", json=flight).json()
        original = [t for t in day["times"] if t["is_original"]]
        assert [t["delay_probability"] for t in original] == [main["delay_probability"]]
        assert original[0]["risk_level"] == main["risk_level"]
        assert day["model_used"] == main["model_used"]
        assert day["forecast_issued"] == (main["forecast"] or {}).get("issued")
        return {t["time"]: t["delay_probability"] is not None for t in day["times"]}

    early, late = times("2026-12-24T05:15:00"), times("2026-12-24T18:15:00")
    assert early["05:15"] and not early["18:15"]
    assert late["18:15"] and not late["05:15"]


def test_departure_times_leave_out_hours_already_gone(stormy_client):
    # It is 06:00 in Los Angeles
    day = stormy_client.post("/departure-times", json={
        "airline": "DL", "origin": "LAX", "destination": "JFK", "scheduled_departure": "2026-12-21T09:30:00"}).json()
    assert day["times"][0]["time"] == "06:30"


def test_weather_factors_add_up(stormy_client):
    from backend.app import model as model_module
    from backend.app.features import request_to_raw_df
    from backend.app.schemas import PredictRequest
    from src.utils.calibration import expit

    mdl = model_module.get_model()
    raw = request_to_raw_df(PredictRequest(airline="DL", origin="LAX", destination="JFK",
                                           scheduled_departure="2026-12-23T22:00:00"))
    w = mdl.weather.predict(raw, mdl._pipeline.transform(raw))
    assert expit(w["base_value"] + sum(w["shap"].values())) == pytest.approx(w["probability"], abs=1e-6)
