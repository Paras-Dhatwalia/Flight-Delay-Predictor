import numpy as np
import pandas as pd
import pytest

from src.weather.features import (LOCAL, MIN_LEAD_HOURS, WEATHER_COLS, ForecastGrid,
                                  WeatherFeatures, to_utc)
from src.weather.nbm import AIRPORTS, parse
from tests.conftest import ROOT


def bulletin(day):
    return parse((ROOT / "tests" / "data" / f"nbs_{day}.txt").read_text())


def at(df, airport, valid):
    return df[(df.airport == airport) & (df.valid == pd.Timestamp(valid))].iloc[0]


@pytest.mark.parametrize("day,valid,temp,gust,ceiling,visibility", [
    ("20240715", "2024-07-18 09:00", 74, 9, 100, 10),
    ("20261221", "2026-12-24 12:00", 58, 43, 6, 1),
])
def test_parse_matches_the_printed_bulletin(day, valid, temp, gust, ceiling, visibility):
    row = at(bulletin(day), "JFK", valid)
    assert (row.temp_f, row.gust_kt, row.ceiling_100ft) == (temp, gust, ceiling)
    assert row.visibility_mi == pytest.approx(visibility)


def test_six_hour_totals_cover_both_steps_of_their_window():
    df = bulletin("20261221")
    assert at(df, "JFK", "2026-12-24 09:00").precip_pct == 99
    assert at(df, "JFK", "2026-12-24 12:00").precip_pct == 99
    assert at(df, "JFK", "2026-12-24 06:00").precip_pct == 53


def test_local_times_become_utc():
    local = pd.Series(pd.to_datetime(["2024-07-01 12:00", "2024-01-01 12:00", "2024-07-01 12:00"]))
    utc = to_utc(local, pd.Series(["JFK", "JFK", "HNL"]))
    assert list(utc) == list(pd.to_datetime(["2024-07-01 16:00", "2024-01-01 17:00", "2024-07-01 22:00"]))


def test_every_airport_has_a_station_and_a_valid_time_zone():
    from zoneinfo import ZoneInfo
    for info in AIRPORTS.values():
        assert info["station"] and ZoneInfo(info["tz"])


def make_grid(first="2024-07-10 12:00", days=8):
    """Temperature encodes which run and which hour a value came from."""
    rows = []
    for r in range(days):
        issued = pd.Timestamp(first) + pd.Timedelta(days=r)
        for airport in ("JFK", "LAX"):
            for lead in range(6, 73, 3):
                rows.append({"airport": airport, "issued": issued,
                             "valid": issued + pd.Timedelta(hours=lead),
                             **dict.fromkeys(LOCAL, 0.0), "temp_f": 1000.0 * r + lead,
                             "gust_kt": 10.0 if airport == "JFK" else 30.0})
    return ForecastGrid(pd.DataFrame(rows))


def flight(date="2024-07-15", dep=1430, origin="JFK", dest="LAX", airline="AA"):
    return pd.DataFrame({"FL_DATE": [pd.Timestamp(date)], "CRS_DEP_TIME": [dep],
                         "OP_CARRIER": [airline], "ORIGIN": [origin], "DEST": [dest]})


@pytest.fixture
def weather():
    return WeatherFeatures().fit(pd.concat([flight(), flight(), flight(),
                                            flight(origin="LAX", dest="JFK")]))


@pytest.mark.parametrize("dep", [5, 600, 859, 900, 901, 1430, 2355])
def test_training_never_uses_a_forecast_issued_too_late(weather, dep):
    row = weather.transform(flight(dep=dep), make_grid(), np.array([360.0])).iloc[0]
    run, lead = divmod(row.origin_temp_f, 1000)
    issued = pd.Timestamp("2024-07-10 12:00") + pd.Timedelta(days=run)
    departs = pd.Timestamp("2024-07-15") + pd.Timedelta(hours=dep // 100 + 4, minutes=dep % 100)
    assert MIN_LEAD_HOURS <= (departs - issued).total_seconds() / 3600 < MIN_LEAD_HOURS + 24
    assert abs(issued + pd.Timedelta(hours=lead) - departs) <= pd.Timedelta(minutes=90)
    # Same run at the destination, six hours later.
    assert row.dest_temp_f - row.origin_temp_f == 6


def test_airline_network_is_weighted_by_where_it_flies(weather):
    row = weather.transform(flight(), make_grid(), np.array([360.0])).iloc[0]
    assert row.airline_network_gust_kt == pytest.approx(0.75 * 10 + 0.25 * 30)


def test_no_forecast_gives_missing_values_not_zeros(weather):
    for date in ("2024-07-01", "2024-12-01"):
        assert weather.transform(flight(date), make_grid(), np.array([360.0])).isna().all(axis=None)


def test_columns_are_stable(weather):
    assert list(weather.transform(flight(), make_grid(), np.array([360.0]))) == WEATHER_COLS
