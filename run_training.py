#!/usr/bin/env python3
"""
run_training.py
===============
End-to-end training for the Flight Delay Prediction system.

    python run_training.py

1. Honest test: fit on Jan-Aug, calibrate on Sep-Oct, score Nov-Dec once.
   These are the numbers to quote; plots and metrics go to reports/.
2. Final model: refit on all 12 months, so every season is represented. Its
   calibration and risk cut-offs come from held-out weeks across the year.

Both steps are done twice: for the base model, and for a weather model used when a
forecast covers the flight. The weather model needs the archived forecasts:

    python -m src.weather.archive 2024 Dataset/weather_2024.parquet
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)

from src.data.loader import load_multiple
from src.data.splitter import get_split_stats, temporal_split
from src.features.pipeline import FeaturePipeline
from src.model.evaluate import evaluate_model, plot_shap_summary
from src.model.train import default_params, save_model, train_lgbm
from src.utils.calibration import Calibration
from src.utils.leakage_check import run_leakage_audit
from src.weather.features import WEATHER_COLS, ForecastGrid, WeatherFeatures

DATA_DIR = PROJECT_ROOT / "Dataset" / "extracted"
WEATHER_FILE = PROJECT_ROOT / "Dataset" / "weather_2024.parquet"
ARTIFACTS_DIR = PROJECT_ROOT / "backend" / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FEATURES = FeaturePipeline.FEATURE_COLS
COLUMNS = ["FL_DATE", "Month", "DayOfWeek", "OP_CARRIER", "ORIGIN", "DEST", "TAIL_NUM",
           "CRS_DEP_TIME", "CRS_ARR_TIME", "CRS_ELAPSED_TIME", "DISTANCE", "y"]
N_WEEK_FOLDS = 4
MAX_ROUNDS = 400  # validation AUC gains only about 0.002 beyond this, for over twice the time
HIGH_RISK_SHARE = 0.10  # the riskiest tenth of flights is labelled "High"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("run_training")


def best_f1_threshold(y, prob) -> float:
    precision, recall, thresholds = precision_recall_curve(y, prob)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-8)
    return float(thresholds[np.argmax(f1)])


def scores(y, prob) -> dict:
    return {
        "pr_auc": round(float(average_precision_score(y, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y, prob)), 4),
        "brier_score": round(float(brier_score_loss(y, prob)), 4),
        "mean_predicted": round(float(np.mean(prob)), 4),
        "actual_delay_rate": round(float(np.mean(y)), 4),
    }


def load_data() -> pd.DataFrame:
    files = sorted(DATA_DIR.glob("month_*.csv"))
    if not files:
        sys.exit(f"No month_*.csv files found in {DATA_DIR}")
    df = load_multiple(files, columns=COLUMNS)
    for col in ("OP_CARRIER", "ORIGIN", "DEST", "TAIL_NUM"):
        df[col] = df[col].astype("category")
    return df


def load_tuned_params() -> dict | None:
    path = ARTIFACTS_DIR / "best_params.json"
    if not path.exists():
        return None
    params = json.loads(path.read_text())
    params.pop("best_pr_auc", None)
    return params


def features_for(train: pd.DataFrame, others: list[pd.DataFrame], grid: ForecastGrid | None):
    """Fit on ``train``. Returns (pipeline, weather, train features, other features).

    Other flights are scored as a traveller would enter them: without a tail number.
    """
    pipeline = FeaturePipeline()
    train_x = pipeline.fit_transform(train)
    other_x = [pipeline.transform(o.assign(TAIL_NUM="UNKNOWN")) for o in others]
    weather = None
    if grid is not None:
        weather = WeatherFeatures().fit(train)
        train_x, *other_x = [
            pd.concat([x, weather.transform(raw, grid, x["scheduled_minutes"].to_numpy())], axis=1)
            for raw, x in zip([train, *others], [train_x, *other_x])]
    return pipeline, weather, train_x, other_x


def honest_test(train_x, val_x, test_x, y_val, y_test, cols, params, plots: bool) -> dict:
    """Train on the past, score the future."""
    model, history = train_lgbm(train_x[cols], train_x["y"], val_x[cols], y_val, params=params,
                                max_rounds=MAX_ROUNDS)
    raw_val = model.predict(val_x[cols])
    calibration = Calibration.fit(raw_val, y_val)
    threshold = best_f1_threshold(y_val, calibration.probability(raw_val))
    metrics = evaluate_model(model, test_x[cols], y_test, threshold=threshold,
                             calibration=calibration, output_dir=REPORTS_DIR if plots else None)
    metrics.update(scores(y_test, calibration.probability(model.predict(test_x[cols]))))
    base = float(y_test.mean())
    metrics["random_baseline_pr_auc"] = round(base, 4)
    metrics["always_average_brier"] = round(base * (1 - base), 4)
    metrics["rounds"] = max(int(history["best_iteration"]), 50)
    if plots:
        plot_shap_summary(model, test_x[cols].sample(5000, random_state=42),
                          output_dir=REPORTS_DIR, max_display=20)
    return metrics


def fit_booster(x: pd.DataFrame, cols: list[str], params: dict, rounds: int) -> lgb.Booster:
    return lgb.train(params, lgb.Dataset(x[cols], x["y"]), num_boost_round=rounds)


def cut_offs(y: pd.Series, raw: np.ndarray) -> dict:
    """Calibration and risk cut-offs from scores on flights the model never saw."""
    calibration = Calibration.fit(raw, y)
    prob = calibration.probability(raw)
    threshold = best_f1_threshold(y, prob)
    high = float(np.quantile(prob, 1 - HIGH_RISK_SHARE))
    labels = np.where(prob < threshold, "Low", np.where(prob < high, "Medium", "High"))
    by_label = pd.DataFrame({"label": labels, "y": y.to_numpy()}).groupby("label")["y"]
    return {
        "threshold": threshold, "high_threshold": high,
        "calibration": {"slope": calibration.slope, "intercept": calibration.intercept},
        "held_out_weeks": {**scores(y, prob),
                           "share_by_risk": (by_label.size() / len(y)).round(3).to_dict(),
                           "late_rate_by_risk": by_label.mean().round(3).to_dict()},
    }


def main() -> None:
    start = time.time()
    df = load_data()
    logger.info("Loaded %d flights.", len(df))
    params = {**default_params(), **(load_tuned_params() or {})}

    variants = {"base": FEATURES}
    grid = None
    if WEATHER_FILE.exists():
        grid = ForecastGrid(pd.read_parquet(WEATHER_FILE))
        variants["weather"] = FEATURES + WEATHER_COLS
    else:
        logger.warning("%s not found: training the base model only.", WEATHER_FILE)
    main_variant = list(variants)[-1]  # plots describe the best model available

    # 1. Honest test
    train, val, test = temporal_split(df)
    logger.info("Split: %s", get_split_stats(train, val, test))
    _, _, train_x, (val_x, test_x) = features_for(train, [val, test], grid)
    if not run_leakage_audit(train_x, target_col="y")["all_passed"]:
        sys.exit("LEAKAGE DETECTED, aborting training.")
    metrics = {}
    for name, cols in variants.items():
        metrics[name] = honest_test(train_x, val_x, test_x, val["y"], test["y"], cols, params,
                                    plots=name == main_variant)
        logger.info("Test (Nov-Dec), %s: %s", name,
                    {k: metrics[name][k] for k in ("pr_auc", "roc_auc", "brier_score",
                                                   "mean_predicted", "actual_delay_rate", "rounds")})
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    del train, val, test, train_x, val_x, test_x

    # 2. Final models: held-out weeks set the cut-offs, then refit on everything
    week = ((df["FL_DATE"] - df["FL_DATE"].min()).dt.days // 7).to_numpy()
    raw = {name: np.empty(len(df)) for name in variants}
    for fold in range(N_WEEK_FOLDS):
        held = week % N_WEEK_FOLDS == fold
        _, _, fit_x, (held_x,) = features_for(df[~held], [df[held]], grid)
        for name, cols in variants.items():
            raw[name][held] = fit_booster(fit_x, cols, params, metrics[name]["rounds"]).predict(held_x[cols])
        logger.info("Held-out weeks: fold %d of %d done.", fold + 1, N_WEEK_FOLDS)
    settings = {name: cut_offs(df["y"], raw[name]) for name in variants}
    for name in variants:
        logger.info("Held-out weeks, %s: %s", name, settings[name]["held_out_weeks"])

    pipeline, weather, full_x, _ = features_for(df, [], grid)
    extra = {**params, "num_boost_round": metrics["base"]["rounds"], "n_features": len(FEATURES),
             **settings["base"]}
    if weather is not None:
        model_file = f"weather_model_{time.strftime('%Y%m%d_%H%M%S')}.txt"
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        fit_booster(full_x, variants["weather"], params, metrics["weather"]["rounds"]).save_model(
            str(ARTIFACTS_DIR / model_file))
        joblib.dump(weather, ARTIFACTS_DIR / "weather.pkl")
        extra["weather"] = {"model_file": model_file, "metrics": metrics["weather"], **settings["weather"]}
    pipeline.save(ARTIFACTS_DIR)
    model = fit_booster(full_x, FEATURES, params, metrics["base"]["rounds"])
    threshold = extra.pop("threshold")
    path = save_model(model, params=extra, metrics=metrics["base"],
                      artifacts_dir=ARTIFACTS_DIR, threshold=threshold)
    (ARTIFACTS_DIR / "feature_cols.json").write_text(json.dumps(FEATURES, indent=2))
    logger.info("Done in %.1f min. Model: %s", (time.time() - start) / 60, path)


if __name__ == "__main__":
    main()
