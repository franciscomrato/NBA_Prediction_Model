"""Derive team season stats and player positions from collected game logs."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from collection.utils import setup_logging, upsert_dataframe
from config import DB_PATH, SEASONS, ensure_directories


TEAM_OUTPUT_COLUMNS = [
    "team_id",
    "team_abbreviation",
    "season",
    "pace",
    "off_rating",
    "def_rating",
    "pts_allowed_per_game",
    "opp_efg_pct",
]

POSITION_OUTPUT_COLUMNS = [
    "player_id",
    "player_name",
    "position_raw",
    "position_group",
]


def _normalize_position(raw_position: str | None) -> str | None:
    if raw_position is None:
        return None
    pos = raw_position.strip().upper()
    if pos in {"G", "G-F", "F-G"}:
        return "Guard" if pos == "G" or pos == "G-F" else "Forward"
    if pos in {"F", "F-C"}:
        return "Forward"
    if pos in {"C", "C-F"}:
        return "Center"
    if pos.startswith("G"):
        return "Guard"
    if pos.startswith("F"):
        return "Forward"
    if pos.startswith("C"):
        return "Center"
    return None


def _derive_team_stats(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    numeric_cols = ["pts", "fgm", "fg3m", "fga", "fta", "tov"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    team_game = (
        df.groupby(["game_id", "game_date", "season", "team_id", "team_abbreviation"], as_index=False)
        .agg(
            team_pts=("pts", "sum"),
            team_fgm=("fgm", "sum"),
            team_fg3m=("fg3m", "sum"),
            team_fga=("fga", "sum"),
            team_fta=("fta", "sum"),
            team_tov=("tov", "sum"),
        )
    )
    team_game["team_poss_proxy"] = team_game["team_fga"] + 0.44 * team_game["team_fta"] + team_game["team_tov"]

    opp = team_game[
        ["game_id", "team_id", "team_pts", "team_fgm", "team_fg3m", "team_fga", "team_poss_proxy"]
    ].rename(
        columns={
            "team_id": "opp_team_id",
            "team_pts": "opp_pts",
            "team_fgm": "opp_fgm",
            "team_fg3m": "opp_fg3m",
            "team_fga": "opp_fga",
            "team_poss_proxy": "opp_poss_proxy",
        }
    )

    merged = team_game.merge(opp, on="game_id", how="inner")
    merged = merged[merged["team_id"] != merged["opp_team_id"]].copy()
    merged = merged.drop_duplicates(subset=["game_id", "team_id"])

    grouped = (
        merged.groupby(["team_id", "team_abbreviation", "season"], as_index=False)
        .agg(
            sum_pts=("team_pts", "sum"),
            sum_poss=("team_poss_proxy", "sum"),
            sum_opp_pts=("opp_pts", "sum"),
            sum_opp_poss=("opp_poss_proxy", "sum"),
            avg_pace_proxy=("team_poss_proxy", "mean"),
            avg_opp_pace_proxy=("opp_poss_proxy", "mean"),
            pts_allowed_per_game=("opp_pts", "mean"),
            sum_opp_fgm=("opp_fgm", "sum"),
            sum_opp_fg3m=("opp_fg3m", "sum"),
            sum_opp_fga=("opp_fga", "sum"),
        )
    )

    grouped["pace"] = (grouped["avg_pace_proxy"] + grouped["avg_opp_pace_proxy"]) / 2.0
    grouped["off_rating"] = np.where(grouped["sum_poss"] > 0, 100 * grouped["sum_pts"] / grouped["sum_poss"], np.nan)
    grouped["def_rating"] = np.where(
        grouped["sum_opp_poss"] > 0,
        100 * grouped["sum_opp_pts"] / grouped["sum_opp_poss"],
        np.nan,
    )
    grouped["opp_efg_pct"] = np.where(
        grouped["sum_opp_fga"] > 0,
        (grouped["sum_opp_fgm"] + 0.5 * grouped["sum_opp_fg3m"]) / grouped["sum_opp_fga"],
        np.nan,
    )

    metric_cols = ["pace", "off_rating", "def_rating", "pts_allowed_per_game", "opp_efg_pct"]
    for col in metric_cols:
        grouped[col] = pd.to_numeric(grouped[col], errors="coerce")
        grouped[col] = grouped[col].fillna(grouped.groupby("season")[col].transform("median"))
        grouped[col] = grouped[col].fillna(grouped[col].median()).fillna(0.0)

    grouped["team_id"] = grouped["team_id"].astype(int)
    return grouped[TEAM_OUTPUT_COLUMNS].copy()


def collect_team_stats() -> None:
    """Derive team-level context and player positions from local raw logs."""
    setup_logging()
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)

    raw = pd.read_sql_query(
        """
        SELECT *
        FROM raw_game_logs
        WHERE season IN ({})
        """.format(",".join(["?"] * len(SEASONS))),
        conn,
        params=SEASONS,
    )
    if raw.empty:
        conn.close()
        raise ValueError("No raw_game_logs rows found. Run collect_game_logs first.")

    team_stats = _derive_team_stats(raw)
    n_rows = upsert_dataframe(conn, "team_stats", team_stats, TEAM_OUTPUT_COLUMNS)
    print(f"Upserted {n_rows} team_stats rows.")

    collect_player_positions(conn)
    conn.close()
    print("Team stat collection complete.")


def collect_player_positions(conn: sqlite3.Connection) -> None:
    """Infer normalized player positions from per-player stat profiles."""
    print("Collecting player positions...")
    players = pd.read_sql_query(
        """
        SELECT
            player_id,
            player_name,
            AVG(ast) AS ast_pg,
            AVG(reb) AS reb_pg,
            AVG(pts) AS pts_pg
        FROM raw_game_logs
        GROUP BY player_id, player_name
        ORDER BY player_id
        """,
        conn,
    )
    if players.empty:
        print("  No game logs available yet. Skipping player positions.")
        return

    existing_ids = set(
        pd.read_sql_query("SELECT player_id FROM player_positions", conn)["player_id"].tolist()
    )

    records: list[dict[str, object]] = []
    for _, row in tqdm(players.iterrows(), total=len(players), desc="positions"):
        player_id = int(row["player_id"])
        if player_id in existing_ids:
            continue

        ast_pg = float(row.get("ast_pg") or 0.0)
        reb_pg = float(row.get("reb_pg") or 0.0)
        pts_pg = float(row.get("pts_pg") or 0.0)

        if ast_pg >= 5.5:
            pos_raw = "G"
        elif reb_pg >= 7.5 and ast_pg < 3.5:
            pos_raw = "C"
        elif pts_pg >= 20 and reb_pg >= 6:
            pos_raw = "F-C"
        else:
            pos_raw = "F"

        records.append(
            {
                "player_id": player_id,
                "player_name": row["player_name"],
                "position_raw": pos_raw,
                "position_group": _normalize_position(pos_raw),
            }
        )

    if records:
        df = pd.DataFrame(records)
        upsert_dataframe(conn, "player_positions", df, POSITION_OUTPUT_COLUMNS)
        print(f"  Upserted {len(df)} player positions.")
    else:
        print("  No new player positions collected.")


if __name__ == "__main__":
    collect_team_stats()
