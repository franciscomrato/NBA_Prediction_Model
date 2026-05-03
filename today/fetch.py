"""Fetch all NBA data needed for today's predictions.

Live schedule:  nba_api.live (CDN, always reliable, no key)
Stats data:     stats.nba.com via direct requests (nba_api wrapper has
                inconsistent header handling, so we call the REST API directly)
Static data:    nba_api.stats.static (local, no network call)
Roster data:    stats.nba.com via direct requests
"""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path
from typing import Any
import sqlite3

import pandas as pd
import requests
from nba_api.stats.static import teams as static_teams

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

# stats.nba.com requires Origin=https://www.nba.com and a modern User-Agent.
_STATS_URL = "https://stats.nba.com/stats/{endpoint}"
_SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"
_STATS_HEADERS = {
    "Accept": "*/*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Host": "stats.nba.com",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) "
        "Gecko/20100101 Firefox/127.0"
    ),
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}
_TIMEOUT = 60


def _stats_request(endpoint: str, params: dict[str, Any]) -> pd.DataFrame:
    """
    Call stats.nba.com/{endpoint} and return the first result set as a DataFrame.
    Retries once on timeout.
    """
    url = _STATS_URL.format(endpoint=endpoint)
    for attempt in range(2):
        try:
            resp = requests.get(url, headers=_STATS_HEADERS, params=params, timeout=_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
            rs = data["resultSets"][0]
            return pd.DataFrame(rs["rowSet"], columns=rs["headers"])
        except requests.exceptions.Timeout:
            if attempt == 0:
                time.sleep(3)
                continue
            raise
    raise RuntimeError(f"Failed to fetch {endpoint}")


# ---------------------------------------------------------------------------
# Season helpers
# ---------------------------------------------------------------------------

def current_season() -> str:
    """Return the current NBA season string, e.g. '2025-26'."""
    today = date.today()
    year = today.year if today.month >= 10 else today.year - 1
    return f"{year}-{(year + 1) % 100:02d}"


def prior_season(season: str) -> str:
    start = int(season.split("-")[0])
    return f"{start - 1}-{start % 100:02d}"


# ---------------------------------------------------------------------------
# Live schedule (CDN — always works)
# ---------------------------------------------------------------------------

def get_todays_games() -> list[dict[str, Any]]:
    """Fetch today's NBA game schedule.

    Primary source: the NBA's static season-schedule JSON, which is always
    up-to-date and covers regular season, play-in, and playoff games.
    Fallback: the nba_api live CDN scoreboard (can lag by ~24 hours).
    """
    today_key = date.today().strftime("%m/%d/%Y 00:00:00")

    def _parse(g: dict) -> dict[str, Any]:
        home, away = g["homeTeam"], g["awayTeam"]
        return {
            "game_id": g["gameId"],
            "status": g.get("gameStatusText", ""),
            "home_team_id": int(home["teamId"]),
            "home_team_abbr": home["teamTricode"],
            "home_team_name": f"{home['teamCity']} {home['teamName']}",
            "away_team_id": int(away["teamId"]),
            "away_team_abbr": away["teamTricode"],
            "away_team_name": f"{away['teamCity']} {away['teamName']}",
        }

    # --- Primary: static season schedule ---
    try:
        resp = requests.get(
            _SCHEDULE_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        for day in resp.json()["leagueSchedule"]["gameDates"]:
            if day["gameDate"] == today_key:
                return [_parse(g) for g in day["games"]]
        return []  # valid response but no games today
    except Exception:
        pass

    # --- Fallback: live CDN scoreboard ---
    from nba_api.live.nba.endpoints.scoreboard import ScoreBoard
    board = ScoreBoard(timeout=30)
    return [_parse(g) for g in board.games.get_dict()]


# ---------------------------------------------------------------------------
# Static team lookup (local, no network)
# ---------------------------------------------------------------------------

def _team_id_to_abbr() -> dict[int, str]:
    """Return {team_id: abbreviation} from nba_api static data (no API call)."""
    return {t["id"]: t["abbreviation"] for t in static_teams.get_teams()}


# ---------------------------------------------------------------------------
# Season-level data
# ---------------------------------------------------------------------------

def get_season_game_logs(season: str) -> pd.DataFrame:
    """
    Fetch all player game logs for the season (regular season + playoffs + play-in).

    Combining all three gives complete rolling-average history during the
    playoffs so recent playoff games factor into the prediction features.

    Returns a DataFrame with lowercase columns including:
      player_id, player_name, team_id, team_abbreviation,
      game_id, game_date (YYYY-MM-DD), matchup, min, pts, reb, ast
    """
    def _fetch(season_type: str) -> pd.DataFrame:
        time.sleep(1)
        try:
            df = _stats_request(
                "leaguegamelog",
                {
                    "Season": season,
                    "SeasonType": season_type,
                    "PlayerOrTeam": "P",
                    "Direction": "DESC",
                    "Sorter": "DATE",
                    "Counter": 0,
                },
            )
            df.columns = [c.lower() for c in df.columns]
            df["game_date"] = pd.to_datetime(df["game_date"]).dt.strftime("%Y-%m-%d")
            for col in ["pts", "reb", "ast", "min", "stl", "blk", "tov", "team_id", "player_id"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df
        except Exception:
            return pd.DataFrame()

    parts = [_fetch("Regular Season")]
    for season_type in ("Playoffs", "PlayIn"):
        part = _fetch(season_type)
        if not part.empty:
            parts.append(part)

    combined = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    if combined.empty:
        return combined
    return combined.sort_values("game_date").reset_index(drop=True)


def get_team_stats(season: str) -> pd.DataFrame:
    """
    Fetch team advanced stats (pace, off_rating, def_rating).
    Adds team_abbreviation from static lookup.

    Tries Regular Season first; falls back to Playoffs then PlayIn if the
    API returns an error (common once the regular season has ended).

    Returns columns: team_id, team_abbreviation, pace, off_rating, def_rating
    """
    params_base = {
        "MeasureType": "Advanced",
        "PerMode": "PerGame",
        "Season": season,
        "LastNGames": 0,
        "Month": 0,
        "OpponentTeamID": 0,
        "PaceAdjust": "N",
        "Period": 0,
        "PlusMinusRank": "N",
        "Rank": "N",
    }

    df = pd.DataFrame()
    for season_type in ("Regular Season", "Playoffs", "PlayIn"):
        time.sleep(1)
        try:
            df = _stats_request(
                "leaguedashteamstats",
                {**params_base, "SeasonType": season_type},
            )
            if not df.empty:
                break
        except Exception:
            continue

    if df.empty:
        return pd.DataFrame(columns=["team_id", "team_abbreviation"])

    df.columns = [c.lower() for c in df.columns]

    abbr_map = _team_id_to_abbr()
    df["team_abbreviation"] = df["team_id"].map(abbr_map)

    keep = ["team_id", "team_abbreviation"]
    for col in ["pace", "off_rating", "def_rating"]:
        if col in df.columns:
            keep.append(col)

    return df[keep].copy()


def derive_team_stats_from_logs(game_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate team stats (pace, off_rating, def_rating) from game logs.

    Used as a fallback when stats.nba.com/leaguedashteamstats is unavailable.
    Pace is estimated from possession proxies (FGA + 0.44·FTA + TOV) rather
    than official tracking, so values will differ slightly from NBA figures.

    Returns columns: team_id, team_abbreviation, pace, off_rating, def_rating
    """
    if game_logs.empty:
        return pd.DataFrame(columns=["team_id", "team_abbreviation"])

    logs = game_logs.copy()
    for col in ["pts", "fga", "fta", "tov"]:
        if col in logs.columns:
            logs[col] = pd.to_numeric(logs[col], errors="coerce").fillna(0)
        else:
            logs[col] = 0.0

    team_game = (
        logs.groupby(["game_id", "team_id"])
        .agg(pts=("pts", "sum"), fga=("fga", "sum"), fta=("fta", "sum"), tov=("tov", "sum"))
        .reset_index()
    )

    game_rows: list[dict[str, Any]] = []
    for _, grp in team_game.groupby("game_id"):
        sides = grp.to_dict("records")
        if len(sides) != 2:
            continue
        for tm, opp in [(sides[0], sides[1]), (sides[1], sides[0])]:
            poss_tm = tm["fga"] + 0.44 * tm["fta"] + tm["tov"]
            poss_opp = opp["fga"] + 0.44 * opp["fta"] + opp["tov"]
            game_rows.append({
                "team_id": tm["team_id"],
                "pts": tm["pts"],
                "opp_pts": opp["pts"],
                "poss_tm": poss_tm,
                "poss_opp": poss_opp,
                "pace": (poss_tm + poss_opp) / 2,
            })

    if not game_rows:
        return pd.DataFrame(columns=["team_id", "team_abbreviation"])

    df = pd.DataFrame(game_rows)
    season_stats = (
        df.groupby("team_id")
        .agg(
            pace=("pace", "mean"),
            total_pts=("pts", "sum"),
            total_poss_tm=("poss_tm", "sum"),
            total_opp_pts=("opp_pts", "sum"),
            total_poss_opp=("poss_opp", "sum"),
        )
        .reset_index()
    )
    season_stats["off_rating"] = (
        season_stats["total_pts"] / season_stats["total_poss_tm"].replace(0, float("nan")) * 100
    ).round(1)
    season_stats["def_rating"] = (
        season_stats["total_opp_pts"] / season_stats["total_poss_opp"].replace(0, float("nan")) * 100
    ).round(1)

    abbr_map = _team_id_to_abbr()
    season_stats["team_abbreviation"] = season_stats["team_id"].map(abbr_map)

    return season_stats[["team_id", "team_abbreviation", "pace", "off_rating", "def_rating"]].copy()


def compute_pts_allowed(game_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Derive pts_allowed_per_game for each team from season game logs.

    Each team's pts_allowed = opponent's total pts in that game, averaged across games.
    """
    if game_logs.empty:
        return pd.DataFrame(columns=["team_id", "pts_allowed_per_game"])

    team_game = (
        game_logs.groupby(["game_id", "team_id"])["pts"]
        .sum()
        .reset_index(name="team_pts")
    )

    allowed_rows: list[dict[str, Any]] = []
    for _, group in team_game.groupby("game_id"):
        rows = group.to_dict("records")
        if len(rows) != 2:
            continue
        a, b = rows[0], rows[1]
        allowed_rows.append({"team_id": a["team_id"], "opp_pts": b["team_pts"]})
        allowed_rows.append({"team_id": b["team_id"], "opp_pts": a["team_pts"]})

    if not allowed_rows:
        return pd.DataFrame(columns=["team_id", "pts_allowed_per_game"])

    return (
        pd.DataFrame(allowed_rows)
        .groupby("team_id")["opp_pts"]
        .mean()
        .reset_index(name="pts_allowed_per_game")
    )


def get_player_season_stats(season: str) -> pd.DataFrame:
    """
    Fetch per-game base + advanced player stats for a season.

    Returns columns: player_id, player_name, pts, reb, ast, min,
                     usg_pct, ts_pct, ast_pct, reb_pct
    """
    time.sleep(1)
    base = _stats_request(
        "leaguedashplayerstats",
        {
            "MeasureType": "Base",
            "PerMode": "PerGame",
            "Season": season,
            "SeasonType": "Regular Season",
            "LastNGames": 0,
            "Month": 0,
            "OpponentTeamID": 0,
            "PaceAdjust": "N",
            "Period": 0,
            "PlusMinusRank": "N",
            "Rank": "N",
        },
    )
    base.columns = [c.lower() for c in base.columns]

    time.sleep(1)
    adv = _stats_request(
        "leaguedashplayerstats",
        {
            "MeasureType": "Advanced",
            "PerMode": "PerGame",
            "Season": season,
            "SeasonType": "Regular Season",
            "LastNGames": 0,
            "Month": 0,
            "OpponentTeamID": 0,
            "PaceAdjust": "N",
            "Period": 0,
            "PlusMinusRank": "N",
            "Rank": "N",
        },
    )
    adv.columns = [c.lower() for c in adv.columns]

    base_cols = ["player_id", "player_name"]
    for col in ["pts", "reb", "ast", "min"]:
        if col in base.columns:
            base_cols.append(col)

    adv_cols = ["player_id"]
    for col in ["usg_pct", "ts_pct", "ast_pct", "reb_pct"]:
        if col in adv.columns:
            adv_cols.append(col)

    merged = base[base_cols].merge(adv[adv_cols], on="player_id", how="left")
    for col in ["player_id"] + [c for c in ["pts", "reb", "ast", "min", "usg_pct", "ts_pct", "ast_pct", "reb_pct"] if c in merged.columns]:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    return merged


def get_team_roster(team_id: int) -> list[int]:
    """
    Return list of player_ids on a team's current roster via stats.nba.com.
    """
    time.sleep(0.6)
    df = _stats_request(
        "commonteamroster",
        {"TeamID": team_id, "Season": current_season()},
    )
    df.columns = [c.lower() for c in df.columns]

    for col in ["player_id", "playerid"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").dropna().astype(int).tolist()
    return []


# ---------------------------------------------------------------------------
# Local DB data
# ---------------------------------------------------------------------------

def get_positions_from_db() -> pd.DataFrame:
    """
    Load player positions from the local SQLite DB if it exists.

    Returns columns: player_id, position_group  (Guard / Forward / Center)
    """
    db_path = ROOT / "data" / "nba_props.db"
    if not db_path.exists():
        return pd.DataFrame(columns=["player_id", "position_group"])
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql_query(
            "SELECT player_id, position_group FROM player_positions WHERE position_group IS NOT NULL",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame(columns=["player_id", "position_group"])
