"""
schemas.py
----------
Pydantic v2 request/response models for the Flight Delay Prediction API.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    airline: str = Field(
        ...,
        description="IATA airline code (2-3 chars), e.g. 'AA'",
        min_length=2,
        max_length=3,
    )
    origin: str = Field(
        ...,
        description="IATA origin airport code (3 chars), e.g. 'JFK'",
        min_length=3,
        max_length=4,
    )
    destination: str = Field(
        ...,
        description="IATA destination airport code (3 chars), e.g. 'LAX'",
        min_length=3,
        max_length=4,
    )
    scheduled_departure: datetime = Field(
        ...,
        description="Scheduled departure datetime, e.g. '2026-07-12T14:30:00'",
    )
    tail_number: Optional[str] = Field(
        None,
        description="Aircraft tail number (optional), e.g. 'N123AA'",
    )

    @field_validator("airline", "origin", "destination", mode="before")
    @classmethod
    def uppercase_strip(cls, v: str) -> str:
        return v.upper().strip()

    model_config = {
        "json_schema_extra": {
            "example": {
                "airline": "AA",
                "origin": "JFK",
                "destination": "LAX",
                "scheduled_departure": "2026-07-12T14:30:00",
                "tail_number": "N123AA",
            }
        }
    }


class FactorItem(BaseModel):
    feature: str
    impact: float = Field(..., description="Change in delay probability, e.g. 0.03 = +3 points")


class FactorDetail(FactorItem):
    value: Optional[float] = Field(None, description="What the model was given for this flight")


class PastRecord(BaseModel):
    """How often flights like this one were late in the training year."""
    level: Literal["airline_route", "route", "airport"]
    late_rate: float
    flights: int


class AirportForecast(BaseModel):
    temp_f: Optional[float]
    wind_kt: Optional[float] = None
    gust_kt: Optional[float]
    thunder_pct: Optional[float]
    precip_pct: Optional[float]
    snow_in: Optional[float]
    low_ceiling_pct: Optional[float]


class Forecast(BaseModel):
    issued: str = Field(..., description="When NOAA issued the forecast (UTC)")
    origin: AirportForecast
    dest: AirportForecast


class PredictResponse(BaseModel):
    delay_probability: float = Field(..., description="P(delay >= 15 min) in [0, 1]")
    prediction: int           = Field(..., description="Binary prediction: 0=on-time, 1=delayed")
    risk_level: str           = Field(..., description="Low | Medium | High")
    top_factors: list[FactorItem] = Field(..., description="Top SHAP feature contributions")
    threshold_used: float     = Field(..., description="Decision threshold applied")
    forecast: Optional[Forecast] = Field(
        None, description="NOAA forecast used, or null when none covers the flight")
    forecast_status: Literal["included", "too_far_ahead", "not_covered", "unavailable"] = Field(
        ..., description="Whether a forecast was used, and if not, why")
    model_used: Literal["weather", "history"] = Field(..., description="Which of the two models answered")
    high_threshold: float = Field(..., description="Probability at which High risk starts")
    late_rate_for_risk: Optional[float] = Field(
        None, description="Share of held-out flights with this risk level that were late")
    baseline: Optional[float] = Field(
        None, description="Where the model starts; baseline + all impacts = delay_probability")
    all_factors: list[FactorDetail] = Field(
        default_factory=list, description="Every feature's contribution, largest first")
    past_record: Optional[PastRecord] = None
    route_seen: bool = Field(..., description="Whether any flight flew this route in the training data")


class DepartureEstimate(BaseModel):
    time: str = Field(..., description="Departure at the origin, HH:MM")
    is_original: bool
    delay_probability: Optional[float] = Field(
        None, description="Null when the model that answered the original flight can't answer this one")
    risk_level: Optional[str] = None


class DepartureTimesResponse(BaseModel):
    model_used: Literal["weather", "history"]
    forecast_issued: Optional[str] = None
    times: list[DepartureEstimate]


class HealthResponse(BaseModel):
    status: str       = Field(..., description="'ok' or 'degraded'")
    model_loaded: bool
    version: str


class ErrorResponse(BaseModel):
    error: str
    detail: str
    field: Optional[str] = Field(None, description="The input to correct, when one is to blame")
