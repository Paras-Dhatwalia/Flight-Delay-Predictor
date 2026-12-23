"""
loader.py
---------
Loads BTS (Bureau of Transportation Statistics) On-Time Performance data
from CSV or Parquet files into a clean pandas DataFrame ready for feature
engineering and modelling.

BTS data source: https://www.transtats.bts.gov/DL_SelectFields.aspx
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BLACKLISTED_COLUMNS: list[str] = [
    "TaxiOut",
    "TaxiIn",
    "WheelsOff",
    "WheelsOn",
    "ActualElapsedTime",
    "AirTime",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
    "DiversionDistance",
    "ActualDeparture",
    "ActualArrival",
    # BTS alternate column names (uppercase variants)
    "TAXI_OUT",
    "TAXI_IN",
    "WHEELS_OFF",
    "WHEELS_ON",
    "ACTUAL_ELAPSED_TIME",
    "AIR_TIME",
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "SECURITY_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "DIVERSION_DISTANCE",
]

# BTS raw column names → pipeline-expected column names
_BTS_COLUMN_MAP: dict[str, str] = {
    "YEAR":               "Year",
    "MONTH":              "Month",
    "DAY_OF_MONTH":       "DayofMonth",
    "DAY_OF_WEEK":        "DayOfWeek",
    "ARR_DELAY":          "ArrDelay",
    "ARR_DEL15":          "ArrDel15",
    "DEP_DELAY":          "DepDelay",
    "DEP_DEL15":          "DepDel15",
    "CANCELLED":          "Cancelled",
    "CANCELLATION_CODE":  "CancellationCode",
}


def load_raw(path: Union[str, Path], year: int = None) -> pd.DataFrame:
    """Load a single BTS On-Time Performance file and apply baseline cleaning.

    Parameters
    ----------
    path : str or Path
        Path to a CSV or Parquet file downloaded from the BTS portal.
    year : int, optional
        Calendar year the file covers. Injected into a ``Year`` column when
        the column is absent.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with binary ``y`` column: 1 = delayed >= 15 min.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    logger.info("Reading file: %s", path)
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, low_memory=False)
    logger.info("Loaded %d rows and %d columns from %s", len(df), df.shape[1], path.name)

    # Normalize BTS column names to pipeline-expected names
    rename_map = {k: v for k, v in _BTS_COLUMN_MAP.items() if k in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)
        logger.info("Renamed %d BTS columns: %s", len(rename_map), list(rename_map.keys()))

    if year is not None and "Year" not in df.columns:
        df["Year"] = year

    # Drop blacklisted / leakage columns
    cols_to_drop = [c for c in BLACKLISTED_COLUMNS if c in df.columns]
    if cols_to_drop:
        logger.warning(
            "Dropping %d blacklisted column(s) to prevent leakage: %s",
            len(cols_to_drop), cols_to_drop,
        )
        df = df.drop(columns=cols_to_drop)

    # Remove phantom trailing columns from BTS CSV format
    phantom = [c for c in df.columns if c.startswith("Unnamed")]
    if phantom:
        df = df.drop(columns=phantom)

    # Determine target column (handle multiple BTS formats)
    has_arr_delay = "ArrDelay" in df.columns
    has_arr_del15 = "ArrDel15" in df.columns
    if not has_arr_delay and not has_arr_del15:
        raise ValueError(
            f"Required columns 'ArrDelay' or 'ArrDel15' are missing from {path.name}. "
            "Ensure the correct BTS On-Time Performance file is supplied."
        )

    # Drop cancelled/diverted flights (null arrival info)
    target_ref = "ArrDelay" if has_arr_delay else "ArrDel15"
    rows_before = len(df)
    df = df.dropna(subset=[target_ref])
    dropped = rows_before - len(df)
    if dropped:
        logger.info(
            "Dropped %d rows with null %s (%.1f%%).",
            dropped, target_ref, 100.0 * dropped / rows_before,
        )

    # Also drop explicitly cancelled flights
    if "Cancelled" in df.columns:
        cancelled_mask = df["Cancelled"].fillna(0).astype(float) > 0
        n_cancelled = int(cancelled_mask.sum())
        if n_cancelled > 0:
            df = df[~cancelled_mask]
            logger.info("Dropped %d cancelled flights.", n_cancelled)

    # Binary classification label: y=1 if delayed >= 15 min
    if has_arr_del15:
        df["y"] = df["ArrDel15"].astype(float).astype(np.int8)
    else:
        df["y"] = (df["ArrDelay"].astype(float) >= 15).astype(np.int8)

    # Drop raw target / near-target columns to prevent leakage
    # ArrDelay/ArrDel15 ARE the target; DepDelay/DepDel15 are actual departure info (not T-24h safe)
    target_drops = [c for c in ["ArrDelay", "ArrDel15", "DepDelay", "DepDel15"] if c in df.columns]
    if target_drops:
        df = df.drop(columns=target_drops)
        logger.info("Dropped target/leakage columns: %s", target_drops)

    if "FL_DATE" in df.columns:
        df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], format="mixed", errors="coerce")
        df = df.sort_values("FL_DATE", ascending=True)
    else:
        logger.warning("Column 'FL_DATE' not found; temporal split will fail.")

    df = df.reset_index(drop=True)

    n_total = len(df)
    n_delayed = int(df["y"].sum())
    n_ontime = n_total - n_delayed
    if "FL_DATE" in df.columns and not df["FL_DATE"].isna().all():
        logger.info(
            "Date range: %s to %s",
            df["FL_DATE"].min().date(), df["FL_DATE"].max().date(),
        )
    logger.info(
        "Class distribution — total: %d | on-time: %d (%.1f%%) | delayed: %d (%.1f%%)",
        n_total, n_ontime, 100.0 * n_ontime / n_total,
        n_delayed, 100.0 * n_delayed / n_total,
    )
    return df


def load_multiple(
    paths: list[Union[str, Path]], columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load and concatenate multiple BTS On-Time Performance files.

    Parameters
    ----------
    paths : list
        Ordered list of file paths (one per month or year).
    columns : list, optional
        Keep only these columns (after renaming); a full year needs far less memory.

    Returns
    -------
    pd.DataFrame
        Combined dataframe sorted by ``FL_DATE`` ascending.
    """
    if not paths:
        raise ValueError("'paths' must contain at least one file path.")

    frames: list[pd.DataFrame] = []
    for p in paths:
        frame = load_raw(p)
        frames.append(frame[columns] if columns else frame)

    combined = pd.concat(frames, ignore_index=True)
    if "FL_DATE" in combined.columns:
        combined = combined.sort_values("FL_DATE", ascending=True)
    combined = combined.reset_index(drop=True)
    logger.info("Combined dataset: %d rows from %d file(s).", len(combined), len(frames))
    return combined


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) < 2:
        print("Usage: python loader.py <path_to_bts_csv> [<path2> ...]")
        sys.exit(0)
    paths = [Path(p) for p in sys.argv[1:]]
    data = load_raw(paths[0]) if len(paths) == 1 else load_multiple(paths)
    print(f"Shape: {data.shape}")
    print(data.head())
