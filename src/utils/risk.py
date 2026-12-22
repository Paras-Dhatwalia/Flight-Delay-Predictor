"""
risk.py
-------
Single source of truth for turning a delay probability into a risk level.

Used by both the FastAPI backend and the Streamlit app so the two can't drift.
"""

from __future__ import annotations

DEFAULT_HIGH: float = 0.6


def risk_level(probability: float, threshold: float, high: float = DEFAULT_HIGH) -> str:
    """Map a probability to ``Low``, ``Medium`` or ``High``.

    ``Low`` means exactly "below the decision threshold", so a flight the model
    predicts as delayed (``probability >= threshold``) is never labelled Low.
    ``high`` comes from training: the riskiest tenth of flights reach it.
    """
    if probability < threshold:
        return "Low"
    if probability < high:
        return "Medium"
    return "High"
