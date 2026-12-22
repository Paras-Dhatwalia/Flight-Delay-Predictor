"""
rates.py
--------
Smoothed historical delay rates for one or more key columns.

    rate(key) = (n_late + s * prior) / (n + s)

``prior`` is the overall delay rate, or a broader rate when ``parent`` is set
(e.g. origin+hour falls back to the origin's own rate when data is thin).

Training rows get out-of-fold rates over contiguous blocks of dates, so a
flight's own outcome never reaches its own features. Everything else, including
live requests, gets rates computed from the full training set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RateSpec:
    name: str
    keys: Tuple[str, ...]
    smoothing: float
    parent: Optional[str] = None  # name of an earlier spec


def key_codes(df: pd.DataFrame, keys: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Integer code per row, plus the string key each code stands for."""
    keys = list(keys)
    codes = df.groupby(keys, sort=False, observed=True, dropna=False).ngroup().to_numpy()
    uniques = df[keys].drop_duplicates()
    labels = ["|".join(map(str, row)) for row in uniques.itertuples(index=False)]
    return codes, labels


class DelayRateEncoder:
    def __init__(self, specs: Sequence[RateSpec], n_folds: int = 5) -> None:
        self.specs = list(specs)
        self.n_folds = n_folds
        self.global_rate: float = 0.5
        self.tables: Dict[str, Dict[str, Tuple[float, float]]] = {}

    def fit_transform(self, df: pd.DataFrame, y: np.ndarray, dates: pd.Series) -> pd.DataFrame:
        y = np.asarray(y, dtype="float64")
        self.global_rate = float(y.mean())
        day = pd.factorize(dates, sort=True)[0]
        fold = day * self.n_folds // (day.max() + 1)

        out: Dict[str, np.ndarray] = {}
        for spec in self.specs:
            codes, labels = key_codes(df, spec.keys)
            n_all = np.bincount(codes, minlength=len(labels)).astype(float)
            late_all = np.bincount(codes, y, minlength=len(labels))
            self.tables[spec.name] = dict(zip(labels, zip(late_all.tolist(), n_all.tolist())))

            rate = np.empty(len(df))
            for f in range(self.n_folds):
                held = fold == f
                if not held.any():
                    continue
                n = n_all - np.bincount(codes[held], minlength=len(labels))
                late = late_all - np.bincount(codes[held], y[held], minlength=len(labels))
                rest = ~held
                overall = y[rest].mean() if rest.any() else self.global_rate
                prior = out[spec.parent][held] if spec.parent else overall
                c = codes[held]
                rate[held] = (late[c] + spec.smoothing * prior) / (n[c] + spec.smoothing)
            out[spec.name] = rate
        return pd.DataFrame(out, index=df.index).astype("float32")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out: Dict[str, np.ndarray] = {}
        for spec in self.specs:
            codes, labels = key_codes(df, spec.keys)
            table = self.tables[spec.name]
            stats = np.array([table.get(k, (0.0, 0.0)) for k in labels])
            prior = out[spec.parent] if spec.parent else self.global_rate
            late, n = stats[codes, 0], stats[codes, 1]
            out[spec.name] = (late + spec.smoothing * prior) / (n + spec.smoothing)
        return pd.DataFrame(out, index=df.index).astype("float32")
