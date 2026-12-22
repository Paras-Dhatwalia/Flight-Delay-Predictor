import numpy as np
import pytest

from src.utils.calibration import Calibration, expit, logit, to_percentage_points


def test_fit_corrects_an_overconfident_model():
    rng = np.random.default_rng(0)
    truth = expit(rng.normal(-1.4, 0.5, 200_000))
    y = rng.random(truth.size) < truth
    raw = expit(2 * logit(truth) + 1)
    fixed = Calibration.fit(raw, y).probability(raw)
    assert abs(fixed.mean() - y.mean()) < 0.002
    assert np.abs(fixed - truth).mean() < 0.01


def test_no_calibration_in_params_changes_nothing():
    assert Calibration.from_params({}).probability(0.3) == pytest.approx(0.3)


def test_points_add_up_to_the_calibrated_prediction():
    cal = Calibration(0.7, -0.3)
    shap, base = {"a": 0.5, "b": -0.2, "c": 0.1}, -1.2
    pts = to_percentage_points(*cal.shap(shap, base))
    raw = expit(base + sum(shap.values()))
    start = expit(0.7 * base - 0.3)
    assert start + sum(pts.values()) == pytest.approx(cal.probability(raw))
    assert pts["a"] > 0 > pts["b"]


def test_points_are_finite_when_effects_cancel():
    pts = to_percentage_points({"a": 0.4, "b": -0.4}, -1.0)
    assert pts["a"] == pytest.approx(-pts["b"]) and np.isfinite(pts["a"])
