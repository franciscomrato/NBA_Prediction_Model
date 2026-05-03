"""Collect historical NBA prop lines from Prop_Odds API."""

from __future__ import annotations

import sqlite3
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests
from nba_api.stats.static import teams
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from collection.utils import fuzzy_lookup, normalise_name, setup_logging, upsert_dataframe
from config import (
    DB_PATH,
    HTTP_TIMEOUT_SECONDS,
    ODDS_API_BASE,
    ODDS_API_KEY,
    ODDS_BOOKMAKERS,
    ODDS_HISTORY_START_DATE,
    ODDS_MARKET_MAP,
    ODDS_SPORT,
    ODDS_TIMEZONE,
    ODDS_TOTAL_MARKET,
    ensure_directories,
)

ODDS_COLUMNS = [
    "game_id",
    "game_date",
    "player_id",
    "player_name_raw",
    "prop_type",
    "line",
    "over_price",
    "under_price",
    "bookmaker",
    "retrieved_at",
]
TOTAL_COLUMNS = [
    "game_id",
    "game_date",
    "line",
    "over_price",
    "under_price",
    "bookmaker",
    "retrieved_at",
]


def _build_team_name_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for team in teams.get_teams():
        abbr = team["abbreviation"]
        variants = {
            team["full_name"],
            f"{team['city']} {team['nickname']}",
            team["nickname"],
            team["city"],
            abbr,
        }
        for variant in variants:
            lookup[normalise_name(variant)] = abbr
    # Common exceptions
    lookup[normalise_name("LA Clippers")] = "LAC"
    lookup[normalise_name("Los Angeles Clippers")] = "LAC"
    lookup[normalise_name("LA Lakers")] = "LAL"
    lookup[normalise_name("Los Angeles Lakers")] = "LAL"
    return lookup


def _request_json(
    endpoint: str,
    params: dict[str, Any],
    *,
    allow_missing: bool = False,
) -> dict[str, Any] | list[Any] | None:
    response = requests.get(endpoint, params=params, timeout=HTTP_TIMEOUT_SECONDS)
    if allow_missing and response.status_code in {400, 404, 422}:
        return None
    response.raise_for_status()
    if not response.text.strip():
        return {}
    return response.json()


def _load_player_lookup(conn: sqlite3.Connection) -> dict[str, int]:
    players_df = pd.read_sql_query(
        "SELECT DISTINCT player_id, player_name FROM raw_game_logs", conn
    )
    lookup: dict[str, int] = {}
    for _, row in players_df.iterrows():
        lookup[normalise_name(row["player_name"])] = int(row["player_id"])
    return lookup


def _load_game_index(conn: sqlite3.Connection) -> dict[str, list[dict[str, Any]]]:
    games = pd.read_sql_query(
        """
        SELECT game_id, game_date, team_abbreviation
        FROM raw_game_logs
        GROUP BY game_id, game_date, team_abbreviation
        """,
        conn,
    )
    grouped = (
        games.groupby(["game_id", "game_date"])["team_abbreviation"]
        .apply(lambda s: sorted(set(s.tolist())))
        .reset_index(name="teams")
    )
    by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, row in grouped.iterrows():
        by_date[row["game_date"]].append(
            {
                "game_id": row["game_id"],
                "teams": set(row["teams"]),
            }
        )
    return by_date


def _extract_games(games_payload: dict[str, Any] | list[Any] | None) -> list[dict[str, Any]]:
    if games_payload is None:
        return []
    if isinstance(games_payload, list):
        return [g for g in games_payload if isinstance(g, dict)]
    if isinstance(games_payload, dict):
        games = games_payload.get("games", [])
        if isinstance(games, list):
            return [g for g in games if isinstance(g, dict)]
    return []


def _map_provider_game_to_nba_game_id(
    provider_game: dict[str, Any],
    requested_date: str,
    game_index: dict[str, list[dict[str, Any]]],
    team_lookup: dict[str, str],
) -> str | None:
    home = team_lookup.get(normalise_name(provider_game.get("home_team", "")))
    away = team_lookup.get(normalise_name(provider_game.get("away_team", "")))
    if not home or not away:
        return None

    wanted = {home, away}
    candidate_dates = [requested_date]
    start_ts = provider_game.get("start_timestamp")
    if isinstance(start_ts, str) and len(start_ts) >= 10:
        start_date = start_ts[:10]
        if start_date not in candidate_dates:
            candidate_dates.append(start_date)

    for date_key in candidate_dates:
        candidates = game_index.get(date_key, [])
        matching = [candidate for candidate in candidates if candidate["teams"] == wanted]
        if len(matching) == 1:
            return matching[0]["game_id"]
        if matching:
            return matching[0]["game_id"]
    return None


def _detect_side(outcome: dict[str, Any]) -> str | None:
    text_parts = [
        str(outcome.get("name") or ""),
        str(outcome.get("description") or ""),
    ]
    tokens: list[str] = []
    for text in text_parts:
        normalized = re.sub(r"[^a-z]+", " ", text.lower()).strip()
        if normalized:
            tokens.extend(normalized.split())
    if "over" in tokens:
        return "over"
    if "under" in tokens:
        return "under"
    return None


def _extract_player_name(outcome: dict[str, Any], side: str) -> str | None:
    name = str(outcome.get("name") or "").strip()
    desc = str(outcome.get("description") or "").strip()
    side_words = {"over", "under"}

    name_low = name.lower()
    desc_low = desc.lower()
    if name_low in side_words and desc:
        return desc
    if desc_low in side_words and name:
        return name
    if side in name_low and desc:
        return desc
    if side in desc_low and name:
        return name
    if name and name_low not in side_words:
        return name
    if desc and desc_low not in side_words:
        return desc
    return None


def _parse_player_market_payload(
    payload: dict[str, Any] | list[Any] | None,
    prop_type: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return rows

    sportsbooks = payload.get("sportsbooks", [])
    if not isinstance(sportsbooks, list):
        return rows

    for sportsbook in sportsbooks:
        if not isinstance(sportsbook, dict):
            continue
        book_key = (
            sportsbook.get("bookie_key")
            or sportsbook.get("sportsbook_key")
            or sportsbook.get("sportsbook")
        )
        if not isinstance(book_key, str):
            continue
        if ODDS_BOOKMAKERS and book_key not in ODDS_BOOKMAKERS:
            continue

        market = sportsbook.get("market", {})
        outcomes = market.get("outcomes", []) if isinstance(market, dict) else []
        if not isinstance(outcomes, list):
            continue

        keyed: dict[tuple[str, float], dict[str, Any]] = {}
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                continue
            side = _detect_side(outcome)
            if side is None:
                continue

            line = outcome.get("handicap")
            try:
                line_value = float(line)
            except (TypeError, ValueError):
                continue

            player_name = _extract_player_name(outcome, side)
            if not player_name:
                continue

            key = (player_name, line_value)
            record = keyed.setdefault(
                key,
                {
                    "player_name_raw": player_name,
                    "prop_type": prop_type,
                    "line": line_value,
                    "over_price": None,
                    "under_price": None,
                    "bookmaker": book_key,
                    "_over_timestamp": "",
                    "_under_timestamp": "",
                },
            )

            timestamp = str(outcome.get("timestamp") or "")
            timestamp_key = "_over_timestamp" if side == "over" else "_under_timestamp"
            if timestamp >= record[timestamp_key]:
                record[timestamp_key] = timestamp
                record["over_price" if side == "over" else "under_price"] = outcome.get("odds")

        for record in keyed.values():
            record.pop("_over_timestamp", None)
            record.pop("_under_timestamp", None)
            if record["over_price"] is None and record["under_price"] is None:
                continue
            rows.append(record)
    return rows


def _parse_total_market_payload(payload: dict[str, Any] | list[Any] | None) -> list[dict[str, Any]]:
    totals: list[dict[str, Any]] = []
    if not isinstance(payload, dict):
        return totals

    sportsbooks = payload.get("sportsbooks", [])
    if not isinstance(sportsbooks, list):
        return totals

    for sportsbook in sportsbooks:
        if not isinstance(sportsbook, dict):
            continue
        book_key = (
            sportsbook.get("bookie_key")
            or sportsbook.get("sportsbook_key")
            or sportsbook.get("sportsbook")
        )
        if not isinstance(book_key, str):
            continue
        if ODDS_BOOKMAKERS and book_key not in ODDS_BOOKMAKERS:
            continue

        market = sportsbook.get("market", {})
        outcomes = market.get("outcomes", []) if isinstance(market, dict) else []
        if not isinstance(outcomes, list):
            continue

        keyed: dict[float, dict[str, Any]] = {}
        for outcome in outcomes:
            if not isinstance(outcome, dict):
                continue
            side = _detect_side(outcome)
            if side is None:
                continue

            line = outcome.get("handicap")
            try:
                line_value = float(line)
            except (TypeError, ValueError):
                continue

            record = keyed.setdefault(
                line_value,
                {
                    "line": line_value,
                    "over_price": None,
                    "under_price": None,
                    "bookmaker": book_key,
                    "_over_timestamp": "",
                    "_under_timestamp": "",
                },
            )
            timestamp = str(outcome.get("timestamp") or "")
            timestamp_key = "_over_timestamp" if side == "over" else "_under_timestamp"
            if timestamp >= record[timestamp_key]:
                record[timestamp_key] = timestamp
                record["over_price" if side == "over" else "under_price"] = outcome.get("odds")

        for record in keyed.values():
            record.pop("_over_timestamp", None)
            record.pop("_under_timestamp", None)
            totals.append(record)
    return totals


def _refresh_consensus_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DELETE FROM odds_consensus;
        INSERT INTO odds_consensus (game_id, player_id, prop_type, consensus_line, n_books)
        SELECT game_id, player_id, prop_type, AVG(line), COUNT(*)
        FROM odds
        GROUP BY game_id, player_id, prop_type;

        DELETE FROM game_totals_consensus;
        INSERT INTO game_totals_consensus (game_id, game_total_line, n_books)
        SELECT game_id, AVG(line), COUNT(*)
        FROM game_totals
        GROUP BY game_id;
        """
    )
    conn.commit()


def collect_odds() -> None:
    """Collect historical games + player props + game totals from Prop_Odds."""
    setup_logging()
    ensure_directories()
    if not ODDS_API_KEY:
        raise ValueError(
            "Missing API key. Set PROP_ODDS_API_KEY (or ODDS_API_KEY) in your .env file."
        )

    conn = sqlite3.connect(DB_PATH)
    player_lookup = _load_player_lookup(conn)
    game_index = _load_game_index(conn)
    team_lookup = _build_team_name_lookup()
    unmatched_players: set[str] = set()

    dates_df = pd.read_sql_query(
        "SELECT DISTINCT game_date FROM raw_game_logs ORDER BY game_date",
        conn,
    )
    dates = [d for d in dates_df["game_date"].tolist() if d >= ODDS_HISTORY_START_DATE]
    if not dates:
        print(
            "No eligible game dates found in raw_game_logs. "
            f"Prop_Odds history starts at {ODDS_HISTORY_START_DATE}."
        )
        conn.close()
        return

    retrieved_at = datetime.now(UTC).isoformat()

    for game_date in tqdm(dates, desc="odds_dates"):
        n_raw_games = pd.read_sql_query(
            "SELECT COUNT(DISTINCT game_id) AS n FROM raw_game_logs WHERE game_date = ?",
            conn,
            params=(game_date,),
        ).iloc[0]["n"]
        n_odds_games = pd.read_sql_query(
            "SELECT COUNT(DISTINCT game_id) AS n FROM odds WHERE game_date = ?",
            conn,
            params=(game_date,),
        ).iloc[0]["n"]
        if n_raw_games > 0 and n_odds_games >= n_raw_games:
            continue

        games_endpoint = f"{ODDS_API_BASE}/games/{ODDS_SPORT}"
        games_payload = _request_json(
            games_endpoint,
            {
                "api_key": ODDS_API_KEY,
                "date": game_date,
                "tz": ODDS_TIMEZONE,
            },
        )
        games_for_date = _extract_games(games_payload)
        if not games_for_date:
            continue

        odds_rows: list[dict[str, Any]] = []
        totals_rows: list[dict[str, Any]] = []

        for provider_game in games_for_date:
            game_id = _map_provider_game_to_nba_game_id(
                provider_game, game_date, game_index, team_lookup
            )
            provider_game_id = provider_game.get("game_id")
            if game_id is None or not isinstance(provider_game_id, str):
                continue
            end_datetime = provider_game.get("start_timestamp")

            for prop_type, market_key in ODDS_MARKET_MAP.items():
                odds_endpoint = f"{ODDS_API_BASE}/odds/{provider_game_id}/{market_key}"
                params: dict[str, Any] = {"api_key": ODDS_API_KEY}
                if isinstance(end_datetime, str) and end_datetime:
                    params["end_datetime"] = end_datetime
                market_payload = _request_json(odds_endpoint, params, allow_missing=True)
                for row in _parse_player_market_payload(market_payload, prop_type):
                    player_id = fuzzy_lookup(player_lookup, row["player_name_raw"], cutoff=0.86)
                    if player_id is None:
                        unmatched_players.add(row["player_name_raw"])
                        continue
                    odds_rows.append(
                        {
                            "game_id": game_id,
                            "game_date": game_date,
                            "player_id": player_id,
                            "player_name_raw": row["player_name_raw"],
                            "prop_type": row["prop_type"],
                            "line": row["line"],
                            "over_price": row["over_price"],
                            "under_price": row["under_price"],
                            "bookmaker": row["bookmaker"],
                            "retrieved_at": retrieved_at,
                        }
                    )

            total_endpoint = f"{ODDS_API_BASE}/odds/{provider_game_id}/{ODDS_TOTAL_MARKET}"
            total_params: dict[str, Any] = {"api_key": ODDS_API_KEY}
            if isinstance(end_datetime, str) and end_datetime:
                total_params["end_datetime"] = end_datetime
            totals_payload = _request_json(total_endpoint, total_params, allow_missing=True)
            for row in _parse_total_market_payload(totals_payload):
                totals_rows.append(
                    {
                        "game_id": game_id,
                        "game_date": game_date,
                        "line": row["line"],
                        "over_price": row["over_price"],
                        "under_price": row["under_price"],
                        "bookmaker": row["bookmaker"],
                        "retrieved_at": retrieved_at,
                    }
                )

        if odds_rows:
            upsert_dataframe(conn, "odds", pd.DataFrame(odds_rows), ODDS_COLUMNS)
        if totals_rows:
            upsert_dataframe(conn, "game_totals", pd.DataFrame(totals_rows), TOTAL_COLUMNS)

    _refresh_consensus_tables(conn)

    if unmatched_players:
        with open("data/unmatched_players.log", "w", encoding="utf-8") as handle:
            for name in sorted(unmatched_players):
                handle.write(f"{name}\n")
        print(f"Saved {len(unmatched_players)} unmatched names to data/unmatched_players.log")

    conn.close()
    print("Odds collection complete.")


if __name__ == "__main__":
    collect_odds()
