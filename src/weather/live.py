"""
live.py
-------
The newest NOAA forecast, kept in memory and refreshed when a newer run is due.
"""

from __future__ import annotations

import logging
import threading
import time

import pandas as pd

from .features import ForecastGrid
from .nbm import download, parse

logger = logging.getLogger(__name__)

RUN_EVERY_HOURS = 6     # these runs carry the 6 to 72 hour steps used in training
CHECK_EVERY = 15 * 60   # seconds between looks for a newer run, or after a failure


class LiveForecast:
    def __init__(self, fetch=None) -> None:
        self._fetch = fetch or download
        self._lock = threading.Lock()
        self._grid: ForecastGrid | None = None
        self._issued: pd.Timestamp | None = None
        self._checked = float("-inf")

    def get(self) -> tuple[ForecastGrid, pd.Timestamp] | None:
        """Latest forecast and its issue time (UTC); None if NOAA can't be reached."""
        with self._lock:
            if time.monotonic() - self._checked > CHECK_EVERY:
                self._refresh()
                self._checked = time.monotonic()
            now = pd.Timestamp.now("UTC").tz_localize(None)
            if self._grid is None or now - self._issued > pd.Timedelta(hours=36):
                return None
            return self._grid, self._issued

    def _refresh(self) -> None:
        now = pd.Timestamp.now("UTC").tz_localize(None)
        newest = now.floor(f"{RUN_EVERY_HOURS}h")
        for back in range(4):
            run = newest - pd.Timedelta(hours=RUN_EVERY_HOURS * back)
            if self._issued is not None and run <= self._issued:
                return
            try:
                text = self._fetch(run, timeout=20)
                if text is None:
                    continue  # not published yet
                self._grid = ForecastGrid(parse(text))
                self._issued = run
                logger.info("Loaded NOAA forecast issued %s UTC.", run)
                return
            except Exception as exc:
                logger.warning("Could not load NOAA forecast %s: %s", run, exc)
                return
