"""Unit tests for today/ev.py pure math functions."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from today.ev import (
    american_to_decimal,
    american_to_implied_prob,
    expected_value,
    kelly_fraction,
    normalize_threshold,
    remove_vig_one_sided,
    remove_vig_two_sided,
    score_offer,
    MarketOffer,
)
from today.predict import QuantilePrediction


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_offer(
    line: float = 19.5,
    over_odds: int = -110,
    under_odds: int | None = -110,
    stat: str = "points",
    is_alt: bool = False,
) -> MarketOffer:
    return MarketOffer(
        player_id=1,
        player_name="Test Player",
        team="TST",
        opponent="OPP",
        game_id="abc123",
        stat=stat,
        line=line,
        over_odds=over_odds,
        under_odds=under_odds,
        is_alt=is_alt,
    )


def _make_pred(alphas=None, values=None) -> QuantilePrediction:
    if alphas is None:
        alphas = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]
    if values is None:
        values = [10.0, 13.0, 15.5, 17.5, 20.0, 22.5, 24.5, 27.0, 32.0]
    return QuantilePrediction(
        alphas=np.array(alphas, dtype=float),
        values=np.array(values, dtype=float),
    )


# ---------------------------------------------------------------------------
# american_to_decimal
# ---------------------------------------------------------------------------

def test_decimal_positive():
    assert american_to_decimal(150) == pytest.approx(1.50)


def test_decimal_negative():
    assert american_to_decimal(-110) == pytest.approx(100 / 110)


def test_decimal_even():
    assert american_to_decimal(100) == pytest.approx(1.00)


# ---------------------------------------------------------------------------
# american_to_implied_prob
# ---------------------------------------------------------------------------

def test_implied_negative():
    assert american_to_implied_prob(-110) == pytest.approx(110 / 210)


def test_implied_positive():
    assert american_to_implied_prob(150) == pytest.approx(100 / 250)


# ---------------------------------------------------------------------------
# remove_vig_two_sided
# ---------------------------------------------------------------------------

def test_vig_removal_even_market():
    fair_over, fair_under = remove_vig_two_sided(-110, -110)
    assert fair_over == pytest.approx(0.5, abs=1e-6)
    assert fair_under == pytest.approx(0.5, abs=1e-6)


def test_vig_removal_sum_to_one():
    fair_over, fair_under = remove_vig_two_sided(150, -180)
    assert fair_over + fair_under == pytest.approx(1.0, abs=1e-9)


def test_vig_removal_asymmetric_direction():
    # Favourite (negative odds) should have higher fair prob
    fair_over, fair_under = remove_vig_two_sided(-150, +130)
    assert fair_over > fair_under


# ---------------------------------------------------------------------------
# expected_value
# ---------------------------------------------------------------------------

def test_ev_breakeven():
    # EV = 0 when model prob equals the raw implied prob (break-even is at
    # implied, not fair: EV = p*decimal - (1-p) = 0 → p = 1/(decimal+1) = implied)
    decimal = american_to_decimal(-110)
    implied = american_to_implied_prob(-110)   # ≈ 0.5238
    ev = expected_value(implied, decimal)
    assert ev == pytest.approx(0.0, abs=1e-9)


def test_ev_positive_edge():
    decimal = american_to_decimal(-110)
    ev = expected_value(0.55, decimal)
    assert ev == pytest.approx(0.05, abs=0.005)


def test_ev_negative():
    decimal = american_to_decimal(-110)
    ev = expected_value(0.40, decimal)
    assert ev < 0


# ---------------------------------------------------------------------------
# kelly_fraction
# ---------------------------------------------------------------------------

def test_kelly_positive_edge():
    decimal = american_to_decimal(-110)
    kf = kelly_fraction(0.55, decimal)
    # Should be a small positive number (~0.05)
    assert 0.03 < kf < 0.10


def test_kelly_negative_clipped():
    decimal = american_to_decimal(-110)
    kf = kelly_fraction(0.40, decimal)
    assert kf == 0.0


def test_kelly_breakeven():
    decimal = american_to_decimal(-110)
    fair, _ = remove_vig_two_sided(-110, -110)
    kf = kelly_fraction(fair, decimal)
    assert kf == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# normalize_threshold
# ---------------------------------------------------------------------------

def test_normalize_half_integer():
    assert normalize_threshold(19.5) == 19.5


def test_normalize_integer():
    assert normalize_threshold(10.0) == 9.5


def test_normalize_integer_25():
    assert normalize_threshold(25.0) == 24.5


# ---------------------------------------------------------------------------
# round-trip: fair probs as model probs → no opportunity
# ---------------------------------------------------------------------------

def test_roundtrip_no_edge():
    """Feeding book's fair probs as model probs should produce edge ≈ 0 → no bet."""
    offer = _make_offer(over_odds=-110, under_odds=-110)
    fair_over, _ = remove_vig_two_sided(-110, -110)  # ≈ 0.5

    # Build a QuantilePrediction where prob_at_least(19.5) returns the fair prob.
    # With fair_over ≈ 0.5, Q50 ≈ 19.5 means P(stat ≥ 19.5) ≈ 0.5.
    pred = _make_pred(
        alphas=[0.05, 0.25, 0.50, 0.75, 0.95],
        values=[10.0, 15.0, 19.5, 25.0, 35.0],
    )
    result = score_offer(offer, pred, min_edge=0.03)
    assert result is None, "Edge should be ~0 when model prob = fair prob"


# ---------------------------------------------------------------------------
# QuantilePrediction
# ---------------------------------------------------------------------------

def test_quantile_pred_monotone():
    # Even if values are not sorted, __post_init__ should fix them.
    pred = QuantilePrediction(
        alphas=np.array([0.25, 0.50, 0.75]),
        values=np.array([20.0, 15.0, 25.0]),  # 15 < 20: crossing at index 1
    )
    assert pred.values[0] <= pred.values[1] <= pred.values[2]


def test_quantile_pred_prob_at_least_clamped():
    pred = _make_pred()
    # Threshold well below Q05 → should be clamped to 0.99, not 1.0
    assert pred.prob_at_least(-999.0) == pytest.approx(0.99)
    # Threshold well above Q95 → should be clamped to 0.01, not 0.0
    assert pred.prob_at_least(999.0) == pytest.approx(0.01)


def test_quantile_pred_median():
    pred = _make_pred()
    # Q50 value is 20.0 in our fixture
    assert pred.median == pytest.approx(20.0, abs=0.5)
