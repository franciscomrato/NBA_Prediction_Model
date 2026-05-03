"""Pure-math EV and Kelly functions for NBA prop betting.

All functions are stateless — no I/O, no side effects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from today.predict import QuantilePrediction

Stat = Literal["points", "rebounds", "assists"]


@dataclass
class MarketOffer:
    """One offered player prop market from a sportsbook."""
    player_id: int | None     # NBA player ID (None if name-match failed)
    player_name: str
    team: str                 # player's team abbreviation
    opponent: str             # opposing team name(s)
    game_id: str              # The Odds API event ID
    stat: str                 # "points" | "rebounds" | "assists"
    line: float               # prop line (e.g. 19.5 or 10.0)
    over_odds: int            # American odds for the over
    under_odds: int | None    # None for one-sided alt-line offers
    is_alt: bool              # True when from an *_alternate market


@dataclass
class BetOpportunity:
    """Scored recommendation from the EV model."""
    offer: MarketOffer
    side: Literal["over", "under"]
    model_prob: float     # model's probability for this side
    fair_prob: float      # vig-removed fair probability
    implied_prob: float   # raw book implied probability (includes vig)
    edge: float           # model_prob − fair_prob
    ev_per_unit: float    # expected value per unit staked
    kelly_fraction: float # raw Kelly fraction (multiply by fractional Kelly externally)
    pred_median: float    # Q50 predicted stat value


# ---------------------------------------------------------------------------
# Core math functions
# ---------------------------------------------------------------------------

def american_to_decimal(odds: int) -> float:
    """Net payout multiplier excluding the returned stake.

    +150 → 1.50  (win $1.50 per $1 staked)
    -110 → 0.909 (win $0.909 per $1 staked)
    """
    if odds > 0:
        return odds / 100.0
    return 100.0 / abs(odds)


def american_to_implied_prob(odds: int) -> float:
    """Raw implied probability including the book's vig."""
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return abs(odds) / (abs(odds) + 100.0)


def remove_vig_two_sided(over_odds: int, under_odds: int) -> tuple[float, float]:
    """Proportional vig removal: divide each side's raw implied by their sum.

    Returns (fair_over, fair_under), which sum to 1.0.
    """
    raw_over = american_to_implied_prob(over_odds)
    raw_under = american_to_implied_prob(under_odds)
    total = raw_over + raw_under
    return raw_over / total, raw_under / total


def remove_vig_one_sided(odds: int) -> float:
    """Approximate fair probability when only one side is offered.

    Assumes a fixed 4.5% vig — this is an approximation; one-sided markets
    don't expose the full overround so the true vig is unknown.
    """
    return american_to_implied_prob(odds) * (1.0 - 0.045)


def expected_value(model_prob: float, decimal_payout: float) -> float:
    """EV per unit staked: model_prob × net_payout − (1 − model_prob) × stake."""
    return model_prob * decimal_payout - (1.0 - model_prob)


def kelly_fraction(model_prob: float, decimal_payout: float) -> float:
    """Raw Kelly fraction: (b·p − q) / b.  Clipped to 0 when negative."""
    b = decimal_payout
    p = model_prob
    q = 1.0 - model_prob
    return max(0.0, (b * p - q) / b)


def normalize_threshold(line: float) -> float:
    """CDF threshold for P(stat ≥ line).

    Half-integer (19.5) → use as-is.
    Integer (10) → subtract 0.5 so P(stat ≥ 9.5) captures the integer boundary.
    """
    if line == int(line):
        return line - 0.5
    return line


# ---------------------------------------------------------------------------
# Scoring and ranking
# ---------------------------------------------------------------------------

def score_offer(
    offer: MarketOffer,
    qpred: "QuantilePrediction",
    min_edge: float = 0.03,
) -> Optional[BetOpportunity]:
    """Compute edge and EV for a market offer.

    Returns None if the best side's edge is below min_edge or if the raw
    Kelly fraction exceeds 0.05 (miscalibration guard).
    """
    threshold = normalize_threshold(offer.line)
    over_prob = qpred.prob_at_least(threshold)
    under_prob = 1.0 - over_prob

    if offer.under_odds is not None:
        fair_over, fair_under = remove_vig_two_sided(offer.over_odds, offer.under_odds)
    else:
        fair_over = remove_vig_one_sided(offer.over_odds)
        fair_under = 1.0 - fair_over

    over_decimal = american_to_decimal(offer.over_odds)
    ev_over = expected_value(over_prob, over_decimal)
    edge_over = over_prob - fair_over

    if offer.under_odds is not None:
        under_decimal = american_to_decimal(offer.under_odds)
        ev_under = expected_value(under_prob, under_decimal)
        edge_under = under_prob - fair_under

        if ev_over >= ev_under:
            side: Literal["over", "under"] = "over"
            model_prob, fair_prob = over_prob, fair_over
            implied = american_to_implied_prob(offer.over_odds)
            edge, ev, decimal = edge_over, ev_over, over_decimal
        else:
            side = "under"
            model_prob, fair_prob = under_prob, fair_under
            implied = american_to_implied_prob(offer.under_odds)
            edge, ev, decimal = edge_under, ev_under, under_decimal
    else:
        side = "over"
        model_prob, fair_prob = over_prob, fair_over
        implied = american_to_implied_prob(offer.over_odds)
        edge, ev, decimal = edge_over, ev_over, over_decimal

    if edge < min_edge:
        return None

    kf = kelly_fraction(model_prob, decimal)
    if kf > 0.05:  # cap: large Kelly signals miscalibration, not edge
        return None

    return BetOpportunity(
        offer=offer,
        side=side,
        model_prob=model_prob,
        fair_prob=fair_prob,
        implied_prob=implied,
        edge=edge,
        ev_per_unit=ev,
        kelly_fraction=kf,
        pred_median=qpred.median,
    )


def rank_opportunities(
    offers: list[MarketOffer],
    predictions: dict[tuple[int, str], "QuantilePrediction"],
    min_edge: float = 0.03,
) -> list[BetOpportunity]:
    """Score all offers and return sorted by EV descending.

    Skips offers whose player_id is None or has no matching prediction.
    """
    results: list[BetOpportunity] = []
    for offer in offers:
        if offer.player_id is None:
            continue
        qpred = predictions.get((offer.player_id, offer.stat))
        if qpred is None:
            continue
        opp = score_offer(offer, qpred, min_edge)
        if opp is not None:
            results.append(opp)
    results.sort(key=lambda x: x.ev_per_unit, reverse=True)
    return results


def dedupe_by_player(opps: list[BetOpportunity]) -> list[BetOpportunity]:
    """Keep only the highest-EV opportunity per player_id."""
    seen: set[int | None] = set()
    out: list[BetOpportunity] = []
    for opp in sorted(opps, key=lambda x: x.ev_per_unit, reverse=True):
        pid = opp.offer.player_id
        if pid not in seen:
            seen.add(pid)
            out.append(opp)
    return out
