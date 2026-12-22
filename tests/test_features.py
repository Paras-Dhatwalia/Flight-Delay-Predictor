import numpy as np
import pandas as pd
import pytest

from src.features.pipeline import RATE_SPECS, FeaturePipeline


def flights(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 200, n)), "D")
    dep = rng.integers(5, 22, n) * 100 + rng.integers(0, 60, n)
    origin = rng.choice(["AAA", "BBB"], n)
    return pd.DataFrame({
        "FL_DATE": dates, "Month": dates.month, "DayOfWeek": dates.dayofweek + 1,
        "OP_CARRIER": rng.choice(["XX", "YY"], n), "ORIGIN": origin,
        "DEST": np.where(origin == "AAA", "BBB", "AAA"),
        "TAIL_NUM": rng.choice(["N1", "N2", "N3"], n),
        "CRS_DEP_TIME": dep, "CRS_ARR_TIME": (dep // 100 + 2) % 24 * 100 + dep % 100,
        "CRS_ELAPSED_TIME": 120.0, "DISTANCE": 700.0,
        "y": (rng.random(n) < 0.2).astype(int),
    })


@pytest.fixture(scope="module")
def fitted():
    df = flights()
    pipe = FeaturePipeline()
    return pipe, df, pipe.fit_transform(df)


def test_one_flight_gets_the_same_features_as_in_a_batch(fitted):
    pipe, df, _ = fitted
    batch = pipe.transform(df.iloc[:50])
    for i in (0, 17, 49):
        pd.testing.assert_frame_equal(pipe.transform(df.iloc[[i]]), batch.iloc[[i]])


def test_app_estimates_do_not_matter_on_a_known_route(fitted):
    pipe, df, _ = fitted
    row = df.iloc[[0]]
    rough = row.assign(CRS_ELAPSED_TIME=999.0, DISTANCE=1.0).drop(columns=["CRS_ARR_TIME", "y"])
    pd.testing.assert_frame_equal(pipe.transform(rough), pipe.transform(row))


def test_unknown_route_uses_the_callers_estimates(fitted):
    pipe, df, _ = fitted
    x = pipe.transform(df.iloc[[0]].assign(DEST="ZZZ", CRS_ELAPSED_TIME=95.0, DISTANCE=400.0))
    assert x["scheduled_minutes"].iloc[0] == 95 and x["distance_miles"].iloc[0] == 400
    assert not pipe.has_route("AAA", "ZZZ") and pipe.has_route("AAA", "BBB")


def test_flight_outcome_never_reaches_its_own_features():
    df = flights()
    flipped = df.copy()
    last_day = df["FL_DATE"] == df["FL_DATE"].max()
    flipped.loc[last_day, "y"] = 1 - flipped.loc[last_day, "y"]
    names = [s.name for s in RATE_SPECS]
    a = FeaturePipeline().fit_transform(df)[names][last_day]
    b = FeaturePipeline().fit_transform(flipped)[names][last_day]
    pd.testing.assert_frame_equal(a, b)


def test_unknown_tail_is_missing_not_guessed(fitted):
    pipe, df, _ = fitted
    x = pipe.transform(df.iloc[[0]].assign(TAIL_NUM="UNKNOWN"))
    assert np.isnan(x["aircraft_delay_rate"].iloc[0])


def test_rate_arithmetic(fitted):
    pipe, df, _ = fitted
    xx = df[df.OP_CARRIER == "XX"]
    expected = (xx.y.sum() + 20 * df.y.mean()) / (len(xx) + 20)
    assert pipe.transform(xx.iloc[[0]])["airline_delay_rate"].iloc[0] == pytest.approx(expected)
