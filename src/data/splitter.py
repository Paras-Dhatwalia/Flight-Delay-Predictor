"""
splitter.py
-----------
Temporal train / validation / test splitting for BTS On-Time Performance data.

Split strategy (calendar-based, NO random shuffling):
    Train : January  – August   (months  1-8)   ~70%
    Val   : September – October  (months  9-10)  ~15%
    Test  : November  – December (months 11-12)  ~15%
"""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)

_TRAIN_MONTHS = frozenset(range(1, 9))    # Jan-Aug
_VAL_MONTHS   = frozenset(range(9, 11))   # Sep-Oct
_TEST_MONTHS  = frozenset(range(11, 13))  # Nov-Dec


def temporal_split(
    df: pd.DataFrame,
    date_col: str = "FL_DATE",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a BTS dataframe into chronologically ordered train/val/test sets.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataframe from :func:`~src.data.loader.load_raw`. Must contain
        ``date_col`` as a ``datetime64`` column.
    date_col : str
        Datetime column used for splitting (default ``"FL_DATE"``).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        ``(train, val, test)`` non-overlapping DataFrames.
    """
    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found. Available: {list(df.columns)}")
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        raise TypeError(
            f"Column '{date_col}' must be datetime64, got '{df[date_col].dtype}'. "
            "Call pd.to_datetime() first."
        )

    month_series = df[date_col].dt.month
    train = df.loc[month_series.isin(_TRAIN_MONTHS)].copy()
    val   = df.loc[month_series.isin(_VAL_MONTHS)].copy()
    test  = df.loc[month_series.isin(_TEST_MONTHS)].copy()

    for name, split_df in (("train", train), ("val", val), ("test", test)):
        if split_df.empty:
            raise ValueError(
                f"The '{name}' split is empty. "
                "Ensure the source data covers all 12 calendar months."
            )

    # Assert chronological ordering
    train_max = train[date_col].max()
    val_min   = val[date_col].min()
    val_max   = val[date_col].max()
    test_min  = test[date_col].min()

    if not (train_max < val_min):
        raise ValueError(
            f"Chronological ordering violated: train max ({train_max.date()}) "
            f"must precede val min ({val_min.date()}). "
            "Check that the data covers exactly one calendar year."
        )
    if not (val_max < test_min):
        raise ValueError(
            f"Chronological ordering violated: val max ({val_max.date()}) "
            f"must precede test min ({test_min.date()})."
        )

    _log_split_info("train", train)
    _log_split_info("val",   val)
    _log_split_info("test",  test)
    logger.info(
        "Temporal split — train: %d | val: %d | test: %d rows",
        len(train), len(val), len(test),
    )
    return train, val, test


def get_split_stats(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    label_col: str = "y",
) -> dict:
    """Return summary statistics (count, delay rate) for each split.

    Returns
    -------
    dict
        ``{"train": {"count": int, "delay_rate": float, ...}, "val": ..., "test": ...}``
    """
    stats: dict = {}
    for name, split_df in (("train", train), ("val", val), ("test", test)):
        count = len(split_df)
        if label_col not in split_df.columns or count == 0:
            stats[name] = {"count": count, "n_delayed": None, "n_ontime": None, "delay_rate": None}
            continue
        n_delayed = int(split_df[label_col].sum())
        n_ontime  = count - n_delayed
        stats[name] = {
            "count":      count,
            "n_delayed":  n_delayed,
            "n_ontime":   n_ontime,
            "delay_rate": round(n_delayed / count, 6),
        }
    return stats


def _log_split_info(name: str, split_df: pd.DataFrame, label_col: str = "y") -> None:
    count = len(split_df)
    if label_col in split_df.columns and count > 0:
        n_delayed  = int(split_df[label_col].sum())
        logger.info("  %-5s → %7d rows | delayed: %d (%.1f%%)",
                    name, count, n_delayed, 100.0 * n_delayed / count)
    else:
        logger.info("  %-5s → %7d rows", name, count)


if __name__ == "__main__":
    import sys, json, logging as _logging
    _logging.basicConfig(level=_logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[2]))
    from src.data.loader import load_raw
    if len(sys.argv) < 2:
        print("Usage: python splitter.py <path_to_bts_csv>")
        sys.exit(0)
    df_all = load_raw(sys.argv[1])
    train_df, val_df, test_df = temporal_split(df_all)
    stats = get_split_stats(train_df, val_df, test_df)
    print(json.dumps(stats, indent=2))
