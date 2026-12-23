"""
predictor.py
------------
The weather-aware model, used by both apps when a forecast covers the flight.
Everything else falls back to the base model.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.utils.calibration import Calibration

from .features import LEADS, STEP, to_utc
from .live import LiveForecast

logger = logging.getLogger(__name__)

SHOWN = ["temp_f", "wind_kt", "gust_kt", "thunder_pct", "precip_pct", "snow_in", "low_ceiling_pct"]


class WeatherPredictor:
    def __init__(self, artifacts_dir: str | Path, params: dict, live: LiveForecast | None = None) -> None:
        artifacts_dir = Path(artifacts_dir)
        own = params["weather"]
        self.model = lgb.Booster(model_file=str(artifacts_dir / own["model_file"]))
        self.features = joblib.load(artifacts_dir / "weather.pkl")
        self.threshold = float(own["threshold"])
        self.high_threshold = float(own["high_threshold"])
        self.calibration = Calibration.from_params(own)
        self.late_rates: Dict[str, float] = own.get("held_out_weeks", {}).get("late_rate_by_risk", {})
        self.live = live or LiveForecast()

    @classmethod
    def load(cls, artifacts_dir: str | Path, params: dict) -> Optional["WeatherPredictor"]:
        """The predictor, or None when no weather model has been trained."""
        if "weather" not in params:
            return None
        try:
            return cls(artifacts_dir, params)
        except Exception as exc:
            logger.warning("Weather model unavailable: %s", exc)
            return None

    def _weather(self, raw_df: pd.DataFrame, base_features: pd.DataFrame, grid) -> pd.DataFrame:
        return self.features.transform(
            raw_df, grid, base_features["scheduled_minutes"].to_numpy(), min_lead_hours=0)

    def missing_reason(self, raw_df: pd.DataFrame, base_features: pd.DataFrame) -> str:
        """Why ``predict`` had no forecast for a flight."""
        latest = self.live.get()
        if latest is None:
            return "unavailable"
        hhmm = int(raw_df["CRS_DEP_TIME"].iloc[0])
        local = pd.to_datetime(raw_df["FL_DATE"]) + pd.Timedelta(hours=hhmm // 100, minutes=hhmm % 100)
        lands = (to_utc(local, raw_df["ORIGIN"]).iloc[0]
                 + pd.Timedelta(minutes=float(np.nan_to_num(base_features["scheduled_minutes"].iloc[0], nan=120.0))))
        reach = latest[1] + pd.Timedelta(hours=float(LEADS[-1]) + STEP / 2)
        # Otherwise NOAA's bulletin lacks one of the two airports
        return "too_far_ahead" if lands >= reach else "not_covered"

    def probabilities(self, raw_df: pd.DataFrame, base_features: pd.DataFrame, latest) -> np.ndarray:
        """Probability per flight on one given forecast; NaN where it doesn't reach."""
        weather = self._weather(raw_df, base_features, latest[0])
        x = pd.concat([base_features, weather], axis=1)[self.model.feature_name()]
        covered = weather[["origin_gust_kt", "dest_gust_kt"]].notna().all(axis=1).to_numpy()
        return np.where(covered, self.calibration.probability(self.model.predict(x)), np.nan)

    def predict(self, raw_df: pd.DataFrame, base_features: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """Prediction for one flight, or None when no forecast covers it."""
        latest = self.live.get()
        if latest is None:
            return None
        grid, issued = latest
        weather = self._weather(raw_df, base_features, grid)
        now = weather.iloc[0]
        if np.isnan(now["origin_gust_kt"]) or np.isnan(now["dest_gust_kt"]):
            return None

        x = pd.concat([base_features, weather], axis=1)[self.model.feature_name()]
        # LightGBM computes the same SHAP values itself; the last column is the baseline.
        contrib = self.model.predict(x, pred_contrib=True)[0]
        shap, base = self.calibration.shap(dict(zip(x.columns, contrib[:-1].tolist())), float(contrib[-1]))
        return {
            "probability": float(self.calibration.probability(self.model.predict(x)[0])),
            "threshold": self.threshold,
            "high_threshold": self.high_threshold,
            "shap": shap,
            "base_value": base,
            "values": x.iloc[0].to_dict(),
            "forecast": {
                "issued": issued.strftime("%Y-%m-%dT%H:%MZ"),
                **{end: {c: (None if np.isnan(now[f"{end}_{c}"]) else round(float(now[f"{end}_{c}"]), 1))
                         for c in SHOWN} for end in ("origin", "dest")},
            },
        }
