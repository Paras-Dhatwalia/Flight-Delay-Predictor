"""
pipeline.py
-----------
Feature pipeline for flight delay prediction, shared by training and both apps.

Every feature is something the app can work out from what a traveller types in
(airline, route, date, departure time, optional tail number) plus tables learned
from past flights. Flight time, distance and arrival time come from those tables
in training too, so the model sees the same inputs in both places.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set, Tuple

import joblib
import numpy as np
import pandas as pd

from .rates import DelayRateEncoder, RateSpec, key_codes

logger = logging.getLogger(__name__)

RATE_SPECS = [
    RateSpec("airline_delay_rate", ("OP_CARRIER",), 20),
    RateSpec("origin_delay_rate", ("ORIGIN",), 20),
    RateSpec("dest_delay_rate", ("DEST",), 20),
    RateSpec("route_delay_rate", ("ORIGIN", "DEST"), 50),
    RateSpec("aircraft_delay_rate", ("TAIL_NUM",), 20),
    RateSpec("origin_hour_delay_rate", ("ORIGIN", "dep_hour"), 100, "origin_delay_rate"),
    RateSpec("dest_hour_delay_rate", ("DEST", "arr_hour"), 100, "dest_delay_rate"),
    RateSpec("airline_hour_delay_rate", ("OP_CARRIER", "dep_hour"), 100, "airline_delay_rate"),
    RateSpec("airline_origin_delay_rate", ("OP_CARRIER", "ORIGIN"), 100, "origin_delay_rate"),
    RateSpec("airline_route_delay_rate", ("OP_CARRIER", "ORIGIN", "DEST"), 50, "route_delay_rate"),
]

# ---------------------------------------------------------------------------
# US Federal Holiday helpers
# ---------------------------------------------------------------------------
_FIXED_HOLIDAYS = [(1, 1), (7, 4), (11, 11), (12, 25)]  # (month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> pd.Timestamp:
    """Return the n-th occurrence (1-indexed, or -1 for last) of weekday in month/year."""
    if n > 0:
        first = pd.Timestamp(year, month, 1)
        delta = (weekday - first.weekday()) % 7
        return first + pd.Timedelta(days=int(delta)) + pd.Timedelta(weeks=n - 1)
    # n == -1: last occurrence
    last = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    delta = (last.weekday() - weekday) % 7
    return last - pd.Timedelta(days=int(delta))


def _variable_holidays(year: int) -> List[pd.Timestamp]:
    return [
        _nth_weekday_of_month(year, 1,  0, 3),   # MLK Day: 3rd Mon Jan
        _nth_weekday_of_month(year, 2,  0, 3),   # Presidents Day: 3rd Mon Feb
        _nth_weekday_of_month(year, 5,  0, -1),  # Memorial Day: last Mon May
        _nth_weekday_of_month(year, 9,  0, 1),   # Labor Day: 1st Mon Sep
        _nth_weekday_of_month(year, 10, 0, 2),   # Columbus Day: 2nd Mon Oct
        _nth_weekday_of_month(year, 11, 3, 4),   # Thanksgiving: 4th Thu Nov
    ]


def _build_holiday_set(years: List[int]) -> Set[pd.Timestamp]:
    holidays: Set[pd.Timestamp] = set()
    for year in years:
        for month, day in _FIXED_HOLIDAYS:
            holidays.add(pd.Timestamp(year, month, day))
        holidays.update(_variable_holidays(year))
    return holidays


# ---------------------------------------------------------------------------
# FeaturePipeline
# ---------------------------------------------------------------------------

def _hhmm_to_minutes(hhmm: pd.Series) -> np.ndarray:
    v = hhmm.to_numpy(dtype="int64")
    return np.clip(v // 100 * 60 + v % 100, 0, 1439)


class FeaturePipeline:
    """Turns raw flights into model features. Fit on training flights only."""

    FEATURE_COLS: List[str] = [
        "departure_minute",
        "arrival_minute",
        "day_of_week",
        "month",
        "is_near_holiday",
        "distance_miles",
        "scheduled_minutes",
        "origin_hourly_flights",
        "dest_hourly_flights",
        *[spec.name for spec in RATE_SPECS],
    ]

    def __init__(self, tail_mask_rate: float = 0.5, seed: int = 42) -> None:
        # Travellers rarely know the tail number, so it is hidden from this share
        # of training flights and the model learns to manage without it.
        self.tail_mask_rate = tail_mask_rate
        self.seed = seed
        self._rates = DelayRateEncoder(RATE_SPECS)
        self._routes: Dict[str, Tuple[float, float, float]] = {}
        self._busyness: Dict[str, Dict[str, float]] = {}
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Private feature builders
    # ------------------------------------------------------------------

    def _fit_routes(self, df: pd.DataFrame) -> None:
        """Typical distance, scheduled minutes and local arrival offset per route."""
        g = pd.DataFrame({
            "ORIGIN": df["ORIGIN"], "DEST": df["DEST"],
            "distance": df["DISTANCE"], "elapsed": df["CRS_ELAPSED_TIME"],
            "offset": (_hhmm_to_minutes(df["CRS_ARR_TIME"])
                       - _hhmm_to_minutes(df["CRS_DEP_TIME"])) % 1440,
        }).groupby(["ORIGIN", "DEST"], observed=True)[["distance", "elapsed", "offset"]].median()
        self._routes = {f"{o}|{d}": tuple(map(float, row))
                        for (o, d), row in zip(g.index, g.to_numpy())}

    def _base_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Schedule features and the key columns the rate tables are looked up by."""
        codes, labels = key_codes(df, ["ORIGIN", "DEST"])
        routes = np.array([self._routes.get(k, (np.nan,) * 3) for k in labels])[codes]
        # Routes not in the training data use the caller's estimates.
        elapsed = np.where(np.isnan(routes[:, 1]),
                           df["CRS_ELAPSED_TIME"].to_numpy(dtype=float), routes[:, 1])
        distance = np.where(np.isnan(routes[:, 0]),
                            df["DISTANCE"].to_numpy(dtype=float), routes[:, 0])
        offset = np.where(np.isnan(routes[:, 2]), np.nan_to_num(elapsed), routes[:, 2])

        dep = _hhmm_to_minutes(df["CRS_DEP_TIME"])
        arr = (dep + offset).astype("int64") % 1440
        out = pd.DataFrame({
            "departure_minute": dep, "arrival_minute": arr,
            "day_of_week": df["DayOfWeek"].to_numpy(), "month": df["Month"].to_numpy(),
            "distance_miles": distance, "scheduled_minutes": elapsed,
            "dep_hour": dep // 60, "arr_hour": arr // 60,
        }, index=df.index)
        for col in ("OP_CARRIER", "ORIGIN", "DEST", "TAIL_NUM"):
            out[col] = df[col]
        out["is_near_holiday"] = self._add_holiday_proximity(df[["FL_DATE"]].copy())["is_near_holiday"]
        return out

    def _fit_busyness(self, base: pd.DataFrame, n_days: int) -> None:
        for name, keys in (("origin_hourly_flights", ["ORIGIN", "dep_hour"]),
                           ("dest_hourly_flights", ["DEST", "arr_hour"])):
            codes, labels = key_codes(base, keys)
            self._busyness[name] = dict(zip(labels, (np.bincount(codes) / n_days).tolist()))

    def _add_busyness(self, base: pd.DataFrame) -> None:
        for name, keys in (("origin_hourly_flights", ["ORIGIN", "dep_hour"]),
                           ("dest_hourly_flights", ["DEST", "arr_hour"])):
            codes, labels = key_codes(base, keys)
            base[name] = np.array([self._busyness[name].get(k, 0.0) for k in labels])[codes]

    def _add_holiday_proximity(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add binary ``is_near_holiday`` = 1 if within 2 days of a US federal holiday."""
        date_col = "FL_DATE" if "FL_DATE" in df.columns else None
        if date_col is None:
            logger.warning("'FL_DATE' not found; is_near_holiday will be 0.")
            df["is_near_holiday"] = 0
            return df

        flight_dates = pd.to_datetime(df[date_col])
        years = sorted(flight_dates.dt.year.unique().tolist())

        # Built from the dates being processed, never stored on the pipeline: a
        # stored set is pickled with the training years and misses later ones.
        all_years = list(range(min(years) - 1, max(years) + 2))
        holiday_set = _build_holiday_set(all_years)

        # Convert holidays to same resolution as the datetime64 array
        # pandas >= 2.0 uses datetime64[us] (microseconds), not ns
        flight_arr = flight_dates.values
        dt_unit = np.datetime_data(flight_arr.dtype)[0]  # 'us', 'ns', etc.
        holiday_dt64 = np.array(
            [np.datetime64(h.isoformat(), dt_unit) for h in holiday_set]
        )
        _CHUNK = 50_000
        _TIMEDELTA_2D = np.timedelta64(2, "D")
        min_days = np.empty(len(df), dtype=float)

        for start in range(0, len(df), _CHUNK):
            end = min(start + _CHUNK, len(df))
            chunk = flight_arr[start:end]
            # Compute absolute day differences (broadcast: flights × holidays)
            diff = np.abs(chunk[:, None] - holiday_dt64[None, :])
            min_diff = diff.min(axis=1)
            # Convert timedelta64 to float days
            min_days[start:end] = min_diff / np.timedelta64(1, "D")

        df["is_near_holiday"] = (min_days <= 2).astype(int)
        logger.info(
            "is_near_holiday: %d / %d rows within 2 days of a US holiday.",
            int(df["is_near_holiday"].sum()), len(df),
        )
        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, train_df: pd.DataFrame, target_col: str = "y") -> pd.DataFrame:
        """Fit every table on training flights; return FEATURE_COLS plus the target."""
        logger.info("FeaturePipeline.fit_transform() on %d rows.", len(train_df))
        self._fit_routes(train_df)
        base = self._base_features(train_df)
        self._fit_busyness(base, train_df["FL_DATE"].nunique())
        self._add_busyness(base)
        y = train_df[target_col].to_numpy()
        rates = self._rates.fit_transform(base, y, train_df["FL_DATE"])
        hidden = np.random.default_rng(self.seed).random(len(base)) < self.tail_mask_rate
        rates.loc[hidden, "aircraft_delay_rate"] = np.nan
        self._is_fitted = True
        return self._finish(base, rates).assign(**{target_col: y})

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted tables to new flights."""
        if not self._is_fitted:
            raise RuntimeError("FeaturePipeline.transform() called before fit_transform().")
        base = self._base_features(df)
        self._add_busyness(base)
        rates = self._rates.transform(base)
        known = base["TAIL_NUM"].astype(str).isin(self._rates.tables["aircraft_delay_rate"].keys())
        rates.loc[~known.to_numpy(), "aircraft_delay_rate"] = np.nan
        return self._finish(base, rates)

    def _finish(self, base: pd.DataFrame, rates: pd.DataFrame) -> pd.DataFrame:
        return pd.concat([base, rates], axis=1)[self.FEATURE_COLS].astype("float32")

    def has_route(self, origin: str, dest: str) -> bool:
        """Whether any training flight flew this route."""
        return f"{origin}|{dest}" in self._routes

    def known(self, table: str) -> Set[str]:
        """Every key a delay-rate table has flights for, e.g. all known origins."""
        return set(self._rates.tables[table])

    def record(self, table: str, *key) -> Tuple[int, int]:
        """(late flights, flights) in the training data for one key."""
        late, flights = self._rates.tables[table].get("|".join(map(str, key)), (0, 0))
        return int(late), int(flights)

    def get_feature_names(self) -> List[str]:
        """Return the ordered list of final model feature column names."""
        return list(self.FEATURE_COLS)

    def save(self, dir_path: str | Path) -> None:
        """Save the fitted pipeline as ``pipeline.pkl``."""
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, dir_path / "pipeline.pkl")
        logger.info("FeaturePipeline saved to '%s/pipeline.pkl'.", dir_path)

    @classmethod
    def load(cls, dir_path: str | Path) -> "FeaturePipeline":
        """Load a saved FeaturePipeline from a directory."""
        pipeline: "FeaturePipeline" = joblib.load(Path(dir_path) / "pipeline.pkl")
        logger.info("FeaturePipeline loaded from '%s'.", dir_path)
        return pipeline
