import json
import re

import joblib
import pytest

from config import AIRLINE_BRANDS, AIRLINES, FEATURE_DISPLAY
from src.features.pipeline import FeaturePipeline
from src.weather.features import WEATHER_COLS
from tests.conftest import ARTIFACTS, ROOT


def test_airline_list_matches_the_training_data():
    path = ARTIFACTS / "pipeline.pkl"
    if not path.exists():
        pytest.skip("trained artifacts are not available")
    assert set(AIRLINES) == set(joblib.load(path)._rates.tables["airline_delay_rate"])


def test_brands_only_for_listed_airlines():
    assert set(AIRLINE_BRANDS) <= set(AIRLINES)


def test_every_feature_has_the_same_label_in_both_apps():
    assert set(FEATURE_DISPLAY) == set(FeaturePipeline.FEATURE_COLS) | set(WEATHER_COLS)
    js = (ROOT / "frontend/src/utils/featureLabels.js").read_text(encoding="utf-8")
    for name, label in FEATURE_DISPLAY.items():
        assert f"  {name}: '{label}'," in js


def test_the_page_offers_exactly_the_flights_the_api_accepts():
    path = ARTIFACTS / "pipeline.pkl"
    if not path.exists():
        pytest.skip("trained artifacts are not available")
    pipeline = joblib.load(path)

    def codes(file, name):
        js = (ROOT / "frontend/src/utils" / file).read_text(encoding="utf-8")
        return set(json.loads(re.search(rf"{name} = (\{{.*?\}})(?=\n|$)", js, re.S).group(1)))

    airports = pipeline.known("origin_delay_rate") | pipeline.known("dest_delay_rate")
    assert codes("airports.js", "AIRPORTS") == airports
    assert codes("places.js", "CITIES") == airports
    assert codes("places.js", "AIRLINES") == pipeline.known("airline_delay_rate")
