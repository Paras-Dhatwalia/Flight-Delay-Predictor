"""
features.py
-----------
Forecast features for a flight: weather at both airports, plus conditions across
the airline's whole network (a storm at a hub delays flights far away from it).

Training picks the newest forecast issued at least ``MIN_LEAD_HOURS`` before
departure, so nothing later than the 24-hour rule allows is ever used.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .nbm import AIRPORTS

MIN_LEAD_HOURS = 25  # the 24-hour rule, plus an hour for NOAA to publish
STEP = 3
LEADS = np.arange(6, 73, STEP)

LOCAL = ["temp_f", "wind_kt", "gust_kt", "thunder_pct", "precip_pct", "precip_in",
         "snow_in", "ceiling_100ft", "low_ceiling_pct", "low_visibility_pct"]
NETWORK = ["gust_kt", "thunder_pct", "low_ceiling_pct", "snow_in"]
NETWORK_STEPS = 4  # the 12 hours up to departure

WEATHER_COLS: List[str] = (
    [f"origin_{c}" for c in LOCAL] + [f"dest_{c}" for c in LOCAL]
    + [f"airline_network_{c}" for c in NETWORK]
)

_CODES = {code: i for i, code in enumerate(AIRPORTS)}


def to_utc(local: pd.Series, airport: pd.Series) -> pd.Series:
    """Local clock times at each airport as timezone-free UTC (NaT if unknown)."""
    out = pd.Series(pd.NaT, index=local.index, dtype="datetime64[ns]")
    zone = airport.astype(object).map(lambda a: AIRPORTS.get(a, {}).get("tz"))
    for tz, idx in zone.groupby(zone).groups.items():
        out.loc[idx] = (local.loc[idx].dt.tz_localize(tz, ambiguous=False, nonexistent="shift_forward")
                        .dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]"))
    return out


class ForecastGrid:
    """Forecasts as an array: [run, airport, lead step, element]."""

    def __init__(self, forecasts: pd.DataFrame) -> None:
        runs = np.sort(forecasts["issued"].unique()).astype("datetime64[h]")
        self.runs = runs
        lead = (forecasts["valid"] - forecasts["issued"]).dt.total_seconds().to_numpy() / 3600
        step = ((lead - LEADS[0]) / STEP).round().astype(int)
        ok = (step >= 0) & (step < len(LEADS)) & (lead % STEP == 0)
        run = np.searchsorted(runs, forecasts["issued"].to_numpy().astype("datetime64[h]"))
        port = forecasts["airport"].astype(object).map(_CODES).to_numpy(dtype=int)
        self.values = np.full((len(runs), len(_CODES), len(LEADS), len(LOCAL)), np.nan, "float32")
        self.values[run[ok], port[ok], step[ok]] = forecasts[LOCAL].to_numpy("float32")[ok]


class WeatherFeatures:
    def __init__(self) -> None:
        self._airlines: Dict[str, int] = {}
        self._weights = np.zeros((0, len(_CODES)), "float32")

    def fit(self, df: pd.DataFrame) -> "WeatherFeatures":
        """Learn how much of each airline's flying leaves from each airport."""
        counts = pd.crosstab(df["OP_CARRIER"].astype(object), df["ORIGIN"].astype(object))
        counts = counts.reindex(columns=list(_CODES), fill_value=0)
        self._airlines = {a: i for i, a in enumerate(counts.index)}
        w = counts.to_numpy().astype("float32")
        self._weights = w / w.sum(1, keepdims=True)
        return self

    def _network(self, grid: ForecastGrid) -> np.ndarray:
        """[run, airline, lead step, element], averaged over the 12 hours up to it."""
        v = grid.values[..., [LOCAL.index(c) for c in NETWORK]]
        known = ~np.isnan(v)
        total = np.einsum("ap,rpse->rase", self._weights, np.where(known, v, 0))
        share = np.einsum("ap,rpse->rase", self._weights, known.astype("float32"))
        mean = total / np.maximum(share, 1e-9)
        mean[share < 0.5] = np.nan
        padded = np.concatenate([mean[:, :, :1]] * (NETWORK_STEPS - 1) + [mean], axis=2)
        return np.stack([padded[:, :, i: i + mean.shape[2]] for i in range(NETWORK_STEPS)]).mean(0)

    def transform(
        self, df: pd.DataFrame, grid: ForecastGrid, scheduled_minutes: np.ndarray,
        min_lead_hours: float = MIN_LEAD_HOURS,
    ) -> pd.DataFrame:
        """Weather columns for each flight; NaN where no suitable forecast exists."""
        hhmm = df["CRS_DEP_TIME"].astype("int64")
        minutes = (hhmm // 100 * 60 + hhmm % 100).clip(0, 1439)
        local = pd.to_datetime(df["FL_DATE"]) + pd.to_timedelta(minutes, unit="min")
        dep = to_utc(local, df["ORIGIN"])
        arr = dep + pd.to_timedelta(np.nan_to_num(scheduled_minutes, nan=120.0), unit="min")

        latest = (dep - pd.Timedelta(hours=min_lead_hours)).to_numpy().astype("datetime64[h]")
        run = np.searchsorted(grid.runs, latest, side="right") - 1
        ok = dep.notna().to_numpy() & (run >= 0)
        run = np.where(ok, run, 0)
        issued = grid.runs[run].astype("datetime64[ns]")

        def step(when: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
            hours = (when.to_numpy().astype("datetime64[ns]") - issued) / np.timedelta64(1, "h")
            hours = np.where(ok, hours, 0.0)
            idx = np.rint((hours - LEADS[0]) / STEP).astype(int)
            return np.clip(idx, 0, len(LEADS) - 1), ok & (idx < len(LEADS))

        origin = df["ORIGIN"].astype(object).map(_CODES)
        dest = df["DEST"].astype(object).map(_CODES)
        airline = df["OP_CARRIER"].astype(object).map(self._airlines)
        dep_step, dep_ok = step(dep)
        arr_step, arr_ok = step(arr)

        def pick(values, column, when, usable):
            usable = usable & column.notna().to_numpy()
            out = values[run, column.fillna(0).to_numpy(dtype=int), when].copy()
            out[~usable] = np.nan
            return out

        return pd.DataFrame(np.hstack([
            pick(grid.values, origin, dep_step, dep_ok),
            pick(grid.values, dest, arr_step, arr_ok),
            pick(self._network(grid), airline, dep_step, dep_ok),
        ]), columns=WEATHER_COLS, index=df.index)
