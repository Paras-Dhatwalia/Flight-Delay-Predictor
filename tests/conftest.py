import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "backend" / "artifacts"
os.environ["ARTIFACTS_DIR"] = str(ARTIFACTS)


@pytest.fixture(scope="session", autouse=True)
def no_network():
    """Tests never contact NOAA; those that need a forecast supply one."""
    from src.weather import live

    real, live.download = live.download, lambda *a, **k: None
    yield
    live.download = real


@pytest.fixture(scope="session")
def client(no_network):
    if not (ARTIFACTS / "pipeline.pkl").exists():
        pytest.skip("trained artifacts are not available")
    from fastapi.testclient import TestClient
    from backend.app.main import app

    with TestClient(app) as c:
        yield c
