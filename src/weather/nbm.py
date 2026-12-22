"""
nbm.py
------
Airport forecasts from NOAA's National Blend of Models (NBM), "NBS" bulletin.

NOAA publishes the bulletins to a public S3 bucket and keeps every past one, so
training uses the forecasts exactly as they were issued and the live app reads
the same product. One bulletin covers all airports in 3-hour steps, 6 to 72
hours ahead.

Format: https://vlab.noaa.gov/web/mdl/nbm-textcard-v4.2
Data:   https://registry.opendata.aws/noaa-nbm
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import requests

BUCKET = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"
AIRPORTS: Dict[str, Dict[str, str]] = json.loads(
    Path(__file__).with_name("airports.json").read_text())

# Bulletin row -> column. Six-hour totals are printed only every second step.
ELEMENTS = {
    "TMP": "temp_f", "WSP": "wind_kt", "GST": "gust_kt", "T03": "thunder_pct",
    "P06": "precip_pct", "Q06": "precip_in", "S06": "snow_in", "I06": "ice_in",
    "CIG": "ceiling_100ft", "IFC": "low_ceiling_pct", "VIS": "visibility_mi",
    "IFV": "low_visibility_pct",
}
SIX_HOUR = ["precip_pct", "precip_in", "snow_in", "ice_in"]
UNITS = {"precip_in": 0.01, "snow_in": 0.1, "ice_in": 0.01, "visibility_mi": 0.1}
_HEADER = re.compile(r"^ (\w+) +NBM.*NBS GUIDANCE", re.M)
MAX_CEILING = 250.0  # stands in for "unlimited", in hundreds of feet


def bulletin_url(issued: pd.Timestamp) -> str:
    return f"{BUCKET}/blend.{issued:%Y%m%d}/{issued:%H}/text/blend_nbstx.t{issued:%H}z"


def download(issued: pd.Timestamp, timeout: float = 60) -> str | None:
    """Bulletin text, or None if NOAA has not published that run."""
    r = requests.get(bulletin_url(issued), timeout=timeout)
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    r.encoding = "ascii"  # skips slow character-set detection on 30 MB
    return r.text


def _row(line: str, width: int) -> np.ndarray:
    """Fixed-width values: three characters each, starting at column 5."""
    cells = (line[5 + 3 * i: 8 + 3 * i].strip() for i in range(width))
    return np.array([float(c) if c else np.nan for c in cells])


def parse(text: str) -> pd.DataFrame:
    """One row per airport and forecast hour, for every airport we know."""
    starts = {m.group(1): m.start() for m in _HEADER.finditer(text)}
    frames = []
    for code, info in AIRPORTS.items():
        start = starts.get(info["station"])
        if start is None:
            continue
        lines = text[start: start + 5000].split("\n")
        header = re.search(r"(\d+)/(\d+)/(\d{4})\s+(\d{4}) UTC", lines[0])
        if header is None:
            continue
        month, day, year, hhmm = map(int, header.groups())
        issued = pd.Timestamp(year, month, day, hhmm // 100)
        rows = {}
        for line in lines[1:]:
            if not line.strip() or "GUIDANCE" in line:
                break
            rows[line[1:4]] = line
        hours = [int(h) for h in rows["FHR"][4:].split()]
        data = {}
        for element, name in ELEMENTS.items():
            v = _row(rows[element], len(hours)) if element in rows else np.full(len(hours), np.nan)
            v[v == -99] = np.nan
            if element == "CIG":
                v = np.where(v == -88, MAX_CEILING, np.minimum(v, MAX_CEILING))
            data[name] = v * UNITS.get(name, 1.0)
        frame = pd.DataFrame(data)
        # A six-hour total belongs to both three-hour steps inside its window.
        frame[SIX_HOUR] = frame[SIX_HOUR].bfill(limit=1)
        frame.insert(0, "airport", code)
        frame.insert(1, "issued", issued)
        frame.insert(2, "valid", issued + pd.to_timedelta(hours, unit="h"))
        frames.append(frame)
    if not frames:
        raise ValueError("No known airports found in the forecast bulletin.")
    return pd.concat(frames, ignore_index=True)
