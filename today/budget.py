"""Credit tracking for The-Odds-API free tier (500 credits/month).

The API returns x-requests-remaining and x-requests-last response headers on
every call.  This module persists those values to disk so remaining budget
is visible across CLI invocations without an extra API call.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_BUDGET_FILE = Path(__file__).resolve().parents[1] / "data" / "odds_api_budget.json"


class BudgetExhaustedError(RuntimeError):
    pass


class TheOddsApiBudget:
    """Tracks The-Odds-API credit usage using response headers."""

    def __init__(self, state_file: Path = _BUDGET_FILE) -> None:
        self.state_file = state_file
        self._state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.state_file.exists():
            try:
                return json.loads(self.state_file.read_text())
            except Exception:
                pass
        return {"remaining": None, "last_used": None}

    def _save(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(self._state, indent=2))

    def record_call(self, response_headers: dict) -> None:
        """Update credit state from API response headers."""
        for key, field in [
            ("x-requests-remaining", "remaining"),
            ("x-requests-last", "last_used"),
        ]:
            val = response_headers.get(key)
            if val is not None:
                try:
                    self._state[field] = int(val)
                except (ValueError, TypeError):
                    pass
        self._save()

    def remaining(self) -> int | None:
        """Credits remaining after the last recorded call."""
        return self._state.get("remaining")

    def credits_used_last(self) -> int | None:
        """Credits consumed by the most recent call."""
        return self._state.get("last_used")


def check_budget(
    budget: TheOddsApiBudget,
    required_credits: int,
    abort_threshold: int = 50,
) -> None:
    """Raise BudgetExhaustedError if proceeding would drop below abort_threshold.

    Proceeds silently when remaining is unknown (first run before any call).
    """
    remaining = budget.remaining()
    if remaining is None:
        return
    after = remaining - required_credits
    if after < abort_threshold:
        raise BudgetExhaustedError(
            f"Would use {required_credits} credits, leaving {after} "
            f"(threshold: {abort_threshold}).  Aborting to protect budget."
        )


def estimate_call_cost(n_markets: int, n_regions: int = 1) -> int:
    """Estimated credit cost for one /events/{id}/odds call: n_markets × n_regions."""
    return n_markets * n_regions
