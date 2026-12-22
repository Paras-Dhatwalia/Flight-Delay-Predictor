"""
archive.py
----------
Download a year of past forecasts for training (about 11 GB read, 18 MB kept).

    python -m src.weather.archive 2024 Dataset/weather_2024.parquet
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.weather.nbm import download, parse

RUN_HOUR = 12  # one forecast run a day


def fetch(issued: pd.Timestamp) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            text = download(issued)
            return None if text is None else parse(text)
        except Exception as exc:
            error = exc
    print(f"{issued}: {error}", file=sys.stderr)
    return None


def main(year: int, out: Path, workers: int = 4) -> None:
    # Flights on 1 January need forecasts from the last days of December.
    runs = pd.date_range(f"{year - 1}-12-29", f"{year}-12-31", freq="D") + pd.Timedelta(hours=RUN_HOUR)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(fetch, runs))
    missing = [str(r.date()) for r, f in zip(runs, results) if f is None]
    df = pd.concat([f for f in results if f is not None], ignore_index=True)
    num = df.select_dtypes("number").columns
    df[num] = df[num].astype("float32")
    df["airport"] = df["airport"].astype("category")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved {len(df):,} rows from {len(runs) - len(missing)} runs to {out}. Missing: {missing or 'none'}")


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
