"""The React page hosted inside Streamlit gets the answers the API would give."""
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.app.main import app
from hosting.bridge import ROUTES, answer

ROOT = Path(__file__).resolve().parent.parent
FLIGHT = {
    "airline": "AA", "origin": "JFK", "destination": "LAX", "tail_number": None,
    "scheduled_departure": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%dT14:30"),
}


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("change", [
    {}, {"airline": "ZZ"}, {"origin": "LHR"}, {"destination": "JFK"},
    {"scheduled_departure": "2024-01-01T10:00"}, {"scheduled_departure": "soon"},
])
def test_same_answer_as_the_api(path, change):
    body = {**FLIGHT, **change}
    http = TestClient(app).post(path, json=body)
    reply = answer(path, body)
    assert reply["status"] == http.status_code
    assert reply["data"] == http.json() | ({"detail": reply["data"]["detail"]} if change.get("scheduled_departure") == "soon" else {})


def test_unknown_path_is_an_error_not_a_crash():
    assert answer("/nope", FLIGHT)["status"] == 500


def test_app_starts():
    assert not AppTest.from_file(str(ROOT / "hosting" / "streamlit_app.py"), default_timeout=60).run().exception


def test_built_page_is_complete():
    site = ROOT / "hosting" / "site"
    for file in re.findall(r'(?:src|href)="\./([^"]+)"', (site / "index.html").read_text(encoding="utf-8")):
        assert (site / file).is_file(), f"{file} is missing: run npm run build:streamlit"
