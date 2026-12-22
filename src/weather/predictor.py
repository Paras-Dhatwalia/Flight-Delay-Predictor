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

from .live import LiveForecast

logger = logging.getLogger(__name__)

SHOWN = ["temp_f", "gust_kt", "thunder_pct", "precip_pct", "snow_in", "low_ceiling_pct"]


class WeatherPredictor:
    def __init__(self, artifacts_dir: str | Path, params: dict, live: LiveForecast | None = None) -> None:
        artifacts_dir = Path(artifacts_dir)
        own = params["weather"]
        self.model = lgb.Booster(model_file=str(artifacts_dir / own["model_file"]))
        self.features = joblib.load(artifacts_dir / "weather.pkl")
        self.threshold = float(own["threshold"])
        self.high_threshold = float(own["high_threshold"])
        self.calibration = Calibration.from_params(own)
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

    def predict(self, raw_df: pd.DataFrame, base_features: pd.DataFrame) -> Optional[Dict[str, Any]]:
        """Prediction for one flight, or None when no forecast covers it."""
        latest = self.live.get()
        if latest is None:
            return None
        grid, issued = latest
        weather = self.features.transform(
            raw_df, grid, base_features["scheduled_minutes"].to_numpy(), min_lead_hours=0)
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
            "forecast": {
                "issued": issued.strftime("%Y-%m-%dT%H:%MZ"),
                **{end: {c: (None if np.isnan(now[f"{end}_{c}"]) else round(float(now[f"{end}_{c}"]), 1))
                         for c in SHOWN} for end in ("origin", "dest")},
            },
        }
