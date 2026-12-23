"""
model.py
--------
LightGBM model loading and inference with SHAP explanations.

Provides a singleton FlightDelayModel that lazy-loads from the artifacts
directory on first use.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.calibration import Calibration, expit, to_percentage_points
from src.weather.predictor import WeatherPredictor
from src.utils.risk import DEFAULT_HIGH, risk_level as to_risk_level

logger = logging.getLogger(__name__)

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError("lightgbm is required: pip install lightgbm") from exc

try:
    import joblib
except ImportError as exc:
    raise ImportError("joblib is required: pip install joblib") from exc

try:
    import shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False
    logger.warning("shap not installed; SHAP factors will be unavailable.")

TOP_N_FACTORS = 5
MIN_RECORD = 100  # flights needed before a past delay rate means much


class FlightDelayModel:
    """Wraps a trained LightGBM model + feature pipeline for inference.

    Typical artifacts directory layout::

        artifacts/
            model_20260101_120000.txt     # LightGBM text model (latest used)
            pipeline_20260101_120000.pkl  # Feature pipeline (latest used)
            params.json                   # {"threshold": 0.45, ...}
    """

    _MODEL_GLOB    = "model_*.txt"
    _PIPELINE_GLOB = "pipeline*.pkl"

    def __init__(self, artifacts_dir: str | Path) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.threshold: float = 0.5
        self.high_threshold: float = DEFAULT_HIGH
        self.calibration = Calibration()
        self.late_rates: dict[str, float] = {}
        self.weather: Optional[WeatherPredictor] = None
        self.version: str = "unknown"
        self.is_loaded: bool = False

        self._model: Optional[lgb.Booster]  = None
        self._pipeline                       = None
        self._explainer                      = None
        self._feature_names: list[str]       = []

        self._load()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _latest_file(self, glob: str) -> Optional[Path]:
        candidates = sorted(
            self.artifacts_dir.glob(glob),
            key=lambda p: p.name,  # names are timestamped; file times change when copied
            reverse=True,
        )
        return candidates[0] if candidates else None

    def _load(self) -> None:
        """Load all artifacts. Sets is_loaded=True only on full success."""
        if not self.artifacts_dir.exists():
            logger.error("Artifacts directory not found: %s", self.artifacts_dir)
            return

        # params.json (optional — provides threshold override)
        params_path = self.artifacts_dir / "params.json"
        if params_path.exists():
            try:
                with params_path.open() as fh:
                    params = json.load(fh)
                self.threshold = float(params.get("threshold", self.threshold))
                self.high_threshold = float(params.get("high_threshold", self.high_threshold))
                self.calibration = Calibration.from_params(params)
                self.late_rates = params.get("held_out_weeks", {}).get("late_rate_by_risk", {})
                self.weather = WeatherPredictor.load(self.artifacts_dir, params)
                logger.info("Loaded params.json; threshold=%.3f", self.threshold)
            except Exception as exc:
                logger.warning("Could not read params.json: %s", exc)

        # LightGBM model
        model_path = self._latest_file(self._MODEL_GLOB)
        if model_path is None:
            logger.error("No model file matching '%s' in %s", self._MODEL_GLOB, self.artifacts_dir)
            return
        try:
            self._model = lgb.Booster(model_file=str(model_path))
            self._feature_names = self._model.feature_name()
            ts_match = re.search(r"model_(.+)\.txt$", model_path.name)
            self.version = ts_match.group(1) if ts_match else model_path.stem
            logger.info("Loaded LightGBM model: %s", model_path.name)
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)
            return

        # Feature pipeline
        pipeline_path = self._latest_file(self._PIPELINE_GLOB)
        if pipeline_path is None:
            logger.error("No pipeline file matching '%s' in %s", self._PIPELINE_GLOB, self.artifacts_dir)
            return
        try:
            self._pipeline = joblib.load(pipeline_path)
            logger.info("Loaded pipeline: %s", pipeline_path.name)
        except Exception as exc:
            logger.error("Failed to load pipeline: %s", exc)
            return

        # SHAP explainer (non-fatal if unavailable)
        if _SHAP_AVAILABLE:
            try:
                self._explainer = shap.TreeExplainer(self._model)
                logger.info("SHAP TreeExplainer initialised.")
            except Exception as exc:
                logger.warning("SHAP explainer init failed: %s", exc)

        self.is_loaded = True
        logger.info("FlightDelayModel ready | version=%s | threshold=%.3f", self.version, self.threshold)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self, raw_df: pd.DataFrame
    ) -> dict:
        """Run inference on a raw (pre-pipeline) feature DataFrame.

        Returns
        -------
        dict with probability, prediction, risk_level, factors, baseline, the two
        cut-offs, and forecast (None when no weather forecast covers the flight)
        """
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded. Check artifacts directory.")

        # Apply feature pipeline
        try:
            transformed = self._pipeline.transform(raw_df)
        except Exception as exc:
            raise ValueError(f"Feature pipeline transform failed: {exc}") from exc

        if self.weather is not None:
            w = self.weather.predict(raw_df, transformed)
            if w is not None:
                return self._answer(
                    w["probability"], w["threshold"], w["high_threshold"], self.weather.late_rates,
                    to_percentage_points(w["shap"], w["base_value"]), w["base_value"], w["values"],
                    forecast=w["forecast"], forecast_status="included", model_used="weather",
                )

        # Select and align feature columns
        feat_df = self._align_features(transformed)

        # Probability
        raw_probs = self._model.predict(feat_df)
        probability = float(self.calibration.probability(raw_probs[0]))

        points, base = self._shap_points(feat_df)
        return self._answer(
            probability, self.threshold, self.high_threshold, self.late_rates,
            points, base, feat_df.iloc[0].to_dict(),
            forecast=None, model_used="history",
            forecast_status="unavailable" if self.weather is None else self.weather.missing_reason(raw_df, transformed),
        )

    @staticmethod
    def _answer(probability, threshold, high_threshold, late_rates, points, base, values, **extra) -> dict:
        risk = to_risk_level(probability, threshold, high_threshold)
        factors = [
            {"feature": n, "impact": round(v, 6),
             "value": None if np.isnan(values[n]) else round(float(values[n]), 4)}
            for n, v in sorted(points.items(), key=lambda x: abs(x[1]), reverse=True)
        ]
        return {
            "probability": probability,
            "prediction": int(probability >= threshold),
            "risk_level": risk,
            "top_factors": [{"feature": f["feature"], "impact": f["impact"]} for f in factors[:TOP_N_FACTORS]],
            "all_factors": factors,
            "baseline": None if base is None else float(expit(base)),
            "threshold": threshold,
            "high_threshold": high_threshold,
            "late_rate_for_risk": late_rates.get(risk),
            **extra,
        }

    def past_record(self, airline: str, origin: str, dest: str) -> Optional[dict]:
        """How often such flights were late, from the narrowest group with enough of them."""
        for level, table, key in (
            ("airline_route", "airline_route_delay_rate", (airline, origin, dest)),
            ("route", "route_delay_rate", (origin, dest)),
            ("airport", "origin_delay_rate", (origin,)),
        ):
            late, flights = self.pipeline.record(table, *key)
            if flights >= MIN_RECORD:
                return {"level": level, "late_rate": round(late / flights, 4), "flights": flights}
        return None

    def departure_times(self, raw_df: pd.DataFrame, earliest: int = 0) -> dict:
        """The same flight at other hours of its day, all answered by one model on one forecast.

        ``earliest`` is the first minute of the day still ahead. Hours at which the
        airport had next to no flights are left out.
        """
        original = int(raw_df["CRS_DEP_TIME"].iloc[0])
        origin = raw_df["ORIGIN"].iloc[0]
        times = [
            t for t in (hour * 100 + original % 100 for hour in range(24))
            if t == original or (
                t // 100 * 60 + t % 100 >= earliest
                and self.pipeline.record("origin_hour_delay_rate", origin, t // 100)[1] >= MIN_RECORD)
        ]
        flights = pd.concat([raw_df] * len(times), ignore_index=True).assign(CRS_DEP_TIME=times)
        features = self.pipeline.transform(flights)

        latest = self.weather.live.get() if self.weather is not None else None
        weather = (np.full(len(times), np.nan) if latest is None
                   else self.weather.probabilities(flights, features, latest))
        uses_weather = not np.isnan(weather[times.index(original)])
        if uses_weather:
            probabilities, cuts = weather, (self.weather.threshold, self.weather.high_threshold)
        else:
            raw = self._model.predict(self._align_features(features))
            # Hours that have a forecast would get the other model's answer
            probabilities = np.where(np.isnan(weather), self.calibration.probability(raw), np.nan)
            cuts = (self.threshold, self.high_threshold)
        return {
            "model_used": "weather" if uses_weather else "history",
            "forecast_issued": latest[1].strftime("%Y-%m-%dT%H:%MZ") if uses_weather else None,
            "times": [
                {"time": f"{t // 100:02d}:{t % 100:02d}", "is_original": t == original,
                 "delay_probability": None if np.isnan(p) else round(float(p), 4),
                 "risk_level": None if np.isnan(p) else to_risk_level(p, *cuts)}
                for t, p in zip(times, probabilities)
            ],
        }

    @property
    def pipeline(self):
        return self._pipeline

    def get_version(self) -> str:
        return self.version

    # ------------------------------------------------------------------
    # Private inference helpers
    # ------------------------------------------------------------------

    def _align_features(self, transformed: pd.DataFrame) -> pd.DataFrame:
        """Ensure the transformed DataFrame has exactly the model's feature columns."""
        if self._feature_names and all(f in transformed.columns for f in self._feature_names):
            return transformed[self._feature_names]
        if self._feature_names and len(transformed.columns) == len(self._feature_names):
            df = transformed.copy()
            df.columns = self._feature_names
            return df
        logger.warning(
            "Feature count mismatch: transformed=%d, model expects=%d.",
            len(transformed.columns), len(self._feature_names),
        )
        return transformed

    def _shap_points(self, feat_df: pd.DataFrame) -> tuple[dict, Optional[float]]:
        """Each feature's share of the probability, and the baseline in log-odds."""
        if self._explainer is None:
            return {}, None
        try:
            shap_vals = self._explainer.shap_values(feat_df)
            if isinstance(shap_vals, list):
                sv = np.array(shap_vals[1][0])
            else:
                sv = np.array(shap_vals[0])
            names = list(feat_df.columns) if len(feat_df.columns) else [f"f{i}" for i in range(len(sv))]
            base = float(np.ravel(self._explainer.expected_value)[-1])
            shap_values, base = self.calibration.shap(dict(zip(names, sv.tolist())), base)
            return to_percentage_points(shap_values, base), base
        except Exception as exc:
            logger.warning("SHAP computation failed: %s", exc)
            return {}, None


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_model_instance: Optional[FlightDelayModel] = None
_model_lock = threading.Lock()  # so that requests arriving together load it once


def get_model() -> FlightDelayModel:
    """Return the global FlightDelayModel singleton (lazy-loaded)."""
    global _model_instance
    with _model_lock:
        if _model_instance is None:
            artifacts_dir = os.environ.get("ARTIFACTS_DIR", "/app/artifacts")
            logger.info("Loading model from: %s", artifacts_dir)
            _model_instance = FlightDelayModel(artifacts_dir=artifacts_dir)
    return _model_instance
