import joblib
import pandas as pd
import pytest

from src.features.pipeline import FeaturePipeline
from tests.conftest import ARTIFACTS


def flags(pipeline, *dates):
    df = pd.DataFrame({"FL_DATE": pd.to_datetime(list(dates))})
    return pipeline._add_holiday_proximity(df)["is_near_holiday"].tolist()


@pytest.mark.parametrize("year", [2024, 2026, 2030])
def test_christmas_window(year):
    assert flags(FeaturePipeline(), f"{year}-12-23", f"{year}-12-24", f"{year}-12-27",
                 f"{year}-12-15", f"{year}-12-22") == [1, 1, 1, 0, 0]


def test_new_year_is_seen_from_previous_december():
    assert flags(FeaturePipeline(), "2026-12-30") == [1]


def test_thanksgiving_2026():
    assert flags(FeaturePipeline(), "2026-11-26", "2026-11-23") == [1, 0]


def test_one_pipeline_handles_different_years_in_turn():
    p = FeaturePipeline()
    assert flags(p, "2024-07-04") == [1]
    assert flags(p, "2027-07-04") == [1]


def test_saved_pipeline_knows_years_after_training():
    path = ARTIFACTS / "pipeline.pkl"
    if not path.exists():
        pytest.skip("trained artifacts are not available")
    assert flags(joblib.load(path), "2026-12-24", "2026-12-15") == [1, 0]
