"""Fetch today's NBA player prop odds from The-Odds-API (DraftKings only).

Two-tier fetch strategy
-----------------------
Broad sweep  (fetch_standard_lines_all_games) — 3 credits × n_games
  Markets: player_points, player_rebounds, player_assists
  One call per game, DraftKings only.

Deep dive    (fetch_alt_lines_for_game) — 6 credits per game
  Markets: above + *_alternate variants
  One call per selected game, DraftKings only.
"""

from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING, Any

import requests

if TYPE_CHECKING:
    from today.budget import TheOddsApiBudget
    from today.ev import MarketOffer

_BASE = "https://api.the-odds-api.com/v4"
_SPORT = "basketball_nba"
_REGION = "us"
_BOOKMAKER = "draftkings"

_STANDARD_MARKETS = "player_points,player_rebounds,player_assists"
_ALT_MARKETS = (
    "player_points,player_rebounds,player_assists,"
    "player_points_alternate,player_rebounds_alternate,player_assists_alternate"
)

_MARKET_MAP: dict[str, str] = {
    "player_points": "points",
    "player_rebounds": "rebounds",
    "player_assists": "assists",
    "player_points_alternate": "points",
    "player_rebounds_alternate": "rebounds",
    "player_assists_alternate": "assists",
}

_ALT_MARKET_KEYS = frozenset({
    "player_points_alternate",
    "player_rebounds_alternate",
    "player_assists_alternate",
})


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return re.sub(r"\.", "", name).lower().strip()


# ---------------------------------------------------------------------------
# Event discovery (0 credits)
# ---------------------------------------------------------------------------

def get_todays_events(api_key: str) -> list[dict[str, str]]:
    """Return today's NBA events as list of {id, home_team, away_team}.

    This call consumes zero credits — the /events endpoint is free.
    """
    resp = requests.get(
        f"{_BASE}/sports/{_SPORT}/events",
        params={"apiKey": api_key},
        timeout=30,
    )
    resp.raise_for_status()
    return [
        {
            "id": str(e["id"]),
            "home_team": str(e.get("home_team", "")),
            "away_team": str(e.get("away_team", "")),
        }
        for e in resp.json()
        if e.get("id")
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _fetch_event_odds(
    api_key: str,
    event_id: str,
    markets: str,
    budget: "TheOddsApiBudget",
) -> dict[str, Any]:
    """Fetch odds for one event from DraftKings only.  Records credit usage."""
    resp = requests.get(
        f"{_BASE}/sports/{_SPORT}/events/{event_id}/odds",
        params={
            "apiKey": api_key,
            "regions": _REGION,
            "markets": markets,
            "bookmakers": _BOOKMAKER,
            "oddsFormat": "american",
        },
        timeout=30,
    )
    resp.raise_for_status()
    budget.record_call(dict(resp.headers))
    return resp.json()


def _parse_outcomes(
    market: dict[str, Any],
    is_alt: bool,
    prop_type: str,
    event: dict[str, str],
    player_name_to_id: dict[str, int],
    player_id_to_team: dict[int, str],
) -> list["MarketOffer"]:
    """Parse one market's outcomes into a list of MarketOffer objects.

    Handles two API formats:
      Format A: outcome["name"]="Over"/"Under", outcome["description"]=player_name
      Format B: outcome["name"]=player_name, outcome["description"]="Over"/"Under"
    """
    from collection.utils import fuzzy_lookup
    from today.ev import MarketOffer

    per_player: dict[str, dict[str, Any]] = {}

    for outcome in market.get("outcomes", []):
        name_field = (outcome.get("name") or "").strip()
        desc_field = (outcome.get("description") or "").strip()
        point = outcome.get("point")
        price = outcome.get("price")

        if point is None or price is None:
            continue

        if name_field.lower() in ("over", "under"):
            side, raw_name = name_field.lower(), desc_field
        elif desc_field.lower() in ("over", "under"):
            side, raw_name = desc_field.lower(), name_field
        else:
            continue  # unrecognised format

        if not raw_name:
            continue

        key = _norm(raw_name)
        if key not in per_player:
            per_player[key] = {"raw_name": raw_name, "line": float(point),
                               "over_price": None, "under_price": None}

        if side == "over":
            per_player[key]["over_price"] = int(price)
            per_player[key]["line"] = float(point)
        else:
            per_player[key]["under_price"] = int(price)

    offers: list["MarketOffer"] = []
    for rec in per_player.values():
        if rec["over_price"] is None:
            continue  # need at least the over to score
        player_id = fuzzy_lookup(player_name_to_id, rec["raw_name"])
        if player_id is None:
            # Try with the raw name using collection normaliser
            pass  # fuzzy_lookup already tried its best
        team = player_id_to_team.get(player_id, "") if player_id else ""
        offers.append(MarketOffer(
            player_id=player_id,
            player_name=rec["raw_name"],
            team=team,
            opponent=f"{event['away_team']} @ {event['home_team']}",
            game_id=event["id"],
            stat=prop_type,
            line=rec["line"],
            over_odds=rec["over_price"],
            under_odds=rec.get("under_price"),
            is_alt=is_alt,
        ))
    return offers


def _extract_offers(
    data: dict[str, Any],
    event: dict[str, str],
    player_name_to_id: dict[str, int],
    player_id_to_team: dict[int, str],
) -> list["MarketOffer"]:
    """Walk bookmakers → markets → outcomes and return all MarketOffers."""
    offers: list["MarketOffer"] = []
    for bookmaker in data.get("bookmakers", []):
        if bookmaker.get("key") != _BOOKMAKER:
            continue
        for market in bookmaker.get("markets", []):
            market_key = market.get("key", "")
            prop_type = _MARKET_MAP.get(market_key)
            if prop_type is None:
                continue
            is_alt = market_key in _ALT_MARKET_KEYS
            offers.extend(_parse_outcomes(
                market, is_alt, prop_type, event,
                player_name_to_id, player_id_to_team,
            ))
    return offers


# ---------------------------------------------------------------------------
# Public fetch functions
# ---------------------------------------------------------------------------

def fetch_standard_lines_all_games(
    api_key: str,
    events: list[dict[str, str]],
    player_name_to_id: dict[str, int],
    budget: "TheOddsApiBudget",
    player_id_to_team: dict[int, str] | None = None,
) -> list["MarketOffer"]:
    """Broad sweep: standard O/U lines for all games from DraftKings.

    Cost: 3 credits × n_games  (3 markets × 1 region).
    Returns empty list — not an exception — if DraftKings hasn't posted for a game.
    """
    pid_to_team = player_id_to_team or {}
    all_offers: list["MarketOffer"] = []

    for event in events:
        try:
            data = _fetch_event_odds(api_key, event["id"], _STANDARD_MARKETS, budget)
        except Exception as exc:
            print(f"  Warning: standard lines unavailable for {event.get('away_team','?')} "
                  f"@ {event.get('home_team','?')}: {exc}")
            continue
        all_offers.extend(_extract_offers(data, event, player_name_to_id, pid_to_team))

    return all_offers


def fetch_alt_lines_for_game(
    api_key: str,
    event: dict[str, str],
    player_name_to_id: dict[str, int],
    budget: "TheOddsApiBudget",
    player_id_to_team: dict[int, str] | None = None,
) -> list["MarketOffer"]:
    """Deep dive: standard + alternate lines for one game from DraftKings.

    Cost: 6 credits  (6 markets × 1 region).
    """
    pid_to_team = player_id_to_team or {}
    try:
        data = _fetch_event_odds(api_key, event["id"], _ALT_MARKETS, budget)
    except Exception as exc:
        print(f"  Warning: alt lines unavailable for {event.get('away_team','?')} "
              f"@ {event.get('home_team','?')}: {exc}")
        return []
    return _extract_offers(data, event, player_name_to_id, pid_to_team)


# ---------------------------------------------------------------------------
# Deprecated — kept for backward compatibility during transition
# ---------------------------------------------------------------------------

def get_todays_props(api_key: str) -> dict[tuple[str, str], dict[str, Any]]:
    """DEPRECATED: use fetch_standard_lines_all_games instead.

    Returns flat dict keyed by (player_name_lower, prop_type) for the old
    _show_game() display function.
    """
    _MARKETS = "player_points,player_rebounds,player_assists"
    _MARKET_LEGACY: dict[str, str] = {
        "player_points": "points",
        "player_rebounds": "rebounds",
        "player_assists": "assists",
    }

    events_resp = requests.get(
        f"{_BASE}/sports/{_SPORT}/events",
        params={"apiKey": api_key},
        timeout=30,
    )
    events_resp.raise_for_status()
    events = events_resp.json()

    props: dict[tuple[str, str], dict[str, Any]] = {}

    for event in events:
        event_id = event.get("id")
        if not event_id:
            continue
        try:
            odds_resp = requests.get(
                f"{_BASE}/sports/{_SPORT}/events/{event_id}/odds",
                params={
                    "apiKey": api_key,
                    "regions": _REGION,
                    "markets": _MARKETS,
                    "oddsFormat": "american",
                },
                timeout=30,
            )
            odds_resp.raise_for_status()
            data = odds_resp.json()
        except Exception as exc:
            print(f"  Warning: could not fetch odds for event {event_id}: {exc}")
            continue

        for bookmaker in data.get("bookmakers", []):
            book_key = bookmaker.get("key", "")
            for market in bookmaker.get("markets", []):
                market_key = market.get("key", "")
                prop_type = _MARKET_LEGACY.get(market_key)
                if prop_type is None:
                    continue

                player_data: dict[str, dict[str, Any]] = {}
                for outcome in market.get("outcomes", []):
                    raw_name = outcome.get("description") or outcome.get("name") or ""
                    side = (outcome.get("name") or "").lower()
                    point = outcome.get("point")
                    price = outcome.get("price")
                    if not raw_name or side not in ("over", "under") or point is None:
                        continue
                    name_key = _norm(raw_name)
                    if name_key not in player_data:
                        player_data[name_key] = {
                            "player_name": raw_name,
                            "prop_type": prop_type,
                            "bookmaker": book_key,
                            "line": float(point),
                            "over_price": None,
                            "under_price": None,
                        }
                    if side == "over":
                        player_data[name_key]["over_price"] = price
                        player_data[name_key]["line"] = float(point)
                    else:
                        player_data[name_key]["under_price"] = price

                for name_key, record in player_data.items():
                    lookup_key = (name_key, prop_type)
                    if lookup_key not in props:
                        props[lookup_key] = record

    return props
