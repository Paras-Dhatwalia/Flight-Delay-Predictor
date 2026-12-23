"""Answers the React page's requests in this process, as the FastAPI backend would over HTTP."""
from __future__ import annotations

import logging

from fastapi import HTTPException
from pydantic import ValidationError

from backend.app import main, model
from backend.app.checks import FlightError
from backend.app.schemas import PredictRequest

logger = logging.getLogger(__name__)

ROUTES = {"/predict": main.predict, "/departure-times": main.departure_times}


def warm_up() -> None:
    loaded = model.get_model()
    if loaded.weather is not None:
        loaded.weather.live.get()


def _error(status: int, error: str, detail: str, field: str | None = None) -> dict:
    return {"status": status, "data": {"error": error, "detail": detail, "field": field}}


def answer(path: str, body: dict) -> dict:
    """The HTTP status and JSON body the backend would send."""
    try:
        return {"status": 200, "data": ROUTES[path](PredictRequest(**body)).model_dump(mode="json")}
    except FlightError as exc:
        return _error(422, "Check the flight", str(exc), exc.field)
    except ValidationError as exc:
        detail = "; ".join(f"{' -> '.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        return _error(422, "Validation Error", detail)
    except HTTPException as exc:
        return _error(exc.status_code, f"HTTP {exc.status_code}", str(exc.detail))
    except Exception:
        logger.exception("Request to %s failed", path)
        return _error(500, "Internal Server Error", "An unexpected error occurred. Please try again later.")
