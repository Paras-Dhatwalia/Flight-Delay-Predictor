import pytest

from src.utils.risk import risk_level


@pytest.mark.parametrize("prob,expected", [
    (0.0, "Low"), (0.2199, "Low"), (0.22, "Medium"), (0.25, "Medium"),
    (0.31, "Medium"), (0.32, "High"), (1.0, "High"),
])
def test_bands(prob, expected):
    assert risk_level(prob, threshold=0.22, high=0.32) == expected


@pytest.mark.parametrize("threshold", [0.1, 0.22, 0.5, 0.8])
def test_low_exactly_when_not_predicted_delayed(threshold):
    for i in range(101):
        p = i / 100
        assert (risk_level(p, threshold) == "Low") == (p < threshold)
