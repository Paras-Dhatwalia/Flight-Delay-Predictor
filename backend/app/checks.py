"""
checks.py
---------
Refuses flights the model knows nothing about. It would otherwise answer them
with an average that looks like a real prediction.
"""

from __future__ import annotations

import pandas as pd

from src.weather.nbm import AIRPORTS

from .schemas import PredictRequest


class FlightError(ValueError):
    """A flight that can't be predicted; ``field`` names the input to correct."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def _check_airport(field: str, code: str, known: set[str]) -> None:
    if code in known:
        return
    if len(code) == 4 and code[0] == "K" and code[1:] in known:
        raise FlightError(field, f"Use the 3-letter airport code {code[1:]} instead of {code}.")
    raise FlightError(field, f"{code} isn't an airport in our data, which covers US airports only.")


def check_flight(request: PredictRequest, pipeline) -> None:
    """Raise FlightError unless the flight is one the model can judge."""
    if request.airline not in pipeline.known("airline_delay_rate"):
        raise FlightError("airline", f"{request.airline} isn't an airline in our data.")
    airports = pipeline.known("origin_delay_rate") | pipeline.known("dest_delay_rate")
    _check_airport("origin", request.origin, airports)
    _check_airport("destination", request.destination, airports)
    if request.origin == request.destination:
        raise FlightError("destination", "Origin and destination are the same airport.")
    if local_departure(request) < local_now(request.origin):
        raise FlightError("scheduled_departure", "This departure time has already passed.")


def local_departure(request: PredictRequest) -> pd.Timestamp:
    """The departure as entered: clock time at the origin airport."""
    return pd.Timestamp(request.scheduled_departure.replace(tzinfo=None))


def local_now(airport: str) -> pd.Timestamp:
    """Clock time at the airport, to the minute."""
    zone = AIRPORTS[airport]["tz"]
    return pd.Timestamp.now("UTC").tz_convert(zone).tz_localize(None).floor("min")
