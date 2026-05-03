"""Derive season-level advanced player stats from collected game logs."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from collection.utils import setup_logging, upsert_dataframe
from config import DB_PATH, SEASONS, ensure_directories


OUTPUT_COLUMNS = [
    "player_id",
    "player_name",
    "season",
    "team_id",
    "gp",
    "min_per_game",
    "usg_pct",
    "ts_pct",
    "net_rating",
    "ast_pct",
    "reb_pct",
    "oreb_pct",
    "dreb_pct",
    "ast_to",
    "pct_fga_3pt",
    "pts_per_game",
    "reb_per_game",
    "ast_per_game",
]


def _derive_advanced_rows(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    numeric_cols = ["min", "pts", "reb", "ast", "tov", "fga", "fg3a", "fta", "plus_minus", "fgm"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["usage_actions"] = df["fga"] + 0.44 * df["fta"] + df["tov"]
    team_game = (
        df.groupby(["game_id", "team_id"], as_index=False)
        .agg(team_usage=("usage_actions", "sum"), team_reb=("reb", "sum"), team_fgm=("fgm", "sum"))
    )
    df = df.merge(team_game, on=["game_id", "team_id"], how="left")

    df["usage_share"] = np.where(df["team_usage"] > 0, df["usage_actions"] / df["team_usage"], np.nan)
    df["reb_share"] = np.where(df["team_reb"] > 0, df["reb"] / df["team_reb"], np.nan)
    df["ast_share"] = np.where(df["team_fgm"] > 0, df["ast"] / df["team_fgm"], np.nan)

    grouped = (
        df.groupby(["player_id", "player_name", "season", "team_id"], as_index=False)
        .agg(
            gp=("game_id", "nunique"),
            min_per_game=("min", "mean"),
            sum_pts=("pts", "sum"),
            sum_reb=("reb", "sum"),
            sum_ast=("ast", "sum"),
            sum_tov=("tov", "sum"),
            sum_fga=("fga", "sum"),
            sum_fg3a=("fg3a", "sum"),
            sum_fta=("fta", "sum"),
            usg_pct=("usage_share", "mean"),
            reb_pct=("reb_share", "mean"),
            ast_pct=("ast_share", "mean"),
            net_rating=("plus_minus", "mean"),
        )
        .sort_values(["player_id", "season", "gp", "min_per_game"], ascending=[True, True, False, False])
    )

    # Keep one row per player-season (best-covered team row for traded players).
    grouped = grouped.groupby(["player_id", "season"], as_index=False).first()

    grouped["usg_pct"] = grouped["usg_pct"] * 100.0
    grouped["reb_pct"] = grouped["reb_pct"] * 100.0
    grouped["ast_pct"] = grouped["ast_pct"] * 100.0
    grouped["ts_pct"] = np.where(
        (grouped["sum_fga"] + 0.44 * grouped["sum_fta"]) > 0,
        grouped["sum_pts"] / (2 * (grouped["sum_fga"] + 0.44 * grouped["sum_fta"])),
        np.nan,
    )
    grouped["oreb_pct"] = grouped["reb_pct"] * 0.35
    grouped["dreb_pct"] = grouped["reb_pct"] * 0.65
    grouped["ast_to"] = np.where(
        grouped["sum_tov"] > 0,
        grouped["sum_ast"] / grouped["sum_tov"],
        grouped["sum_ast"],
    )
    grouped["pct_fga_3pt"] = np.where(grouped["sum_fga"] > 0, grouped["sum_fg3a"] / grouped["sum_fga"], np.nan)

    grouped["pts_per_game"] = np.where(grouped["gp"] > 0, grouped["sum_pts"] / grouped["gp"], 0.0)
    grouped["reb_per_game"] = np.where(grouped["gp"] > 0, grouped["sum_reb"] / grouped["gp"], 0.0)
    grouped["ast_per_game"] = np.where(grouped["gp"] > 0, grouped["sum_ast"] / grouped["gp"], 0.0)

    metric_cols = [
        "min_per_game",
        "usg_pct",
        "ts_pct",
        "net_rating",
        "ast_pct",
        "reb_pct",
        "oreb_pct",
        "dreb_pct",
        "ast_to",
        "pct_fga_3pt",
        "pts_per_game",
        "reb_per_game",
        "ast_per_game",
    ]
    for col in metric_cols:
        grouped[col] = pd.to_numeric(grouped[col], errors="coerce")
        grouped[col] = grouped[col].fillna(grouped.groupby("season")[col].transform("median"))
        grouped[col] = grouped[col].fillna(grouped[col].median()).fillna(0.0)

    grouped["ts_pct"] = grouped["ts_pct"].clip(lower=0.0, upper=1.0)
    grouped["pct_fga_3pt"] = grouped["pct_fga_3pt"].clip(lower=0.0, upper=1.0)
    grouped["gp"] = grouped["gp"].astype(int)
    grouped["player_id"] = grouped["player_id"].astype(int)
    grouped["team_id"] = grouped["team_id"].astype(int)

    return grouped[OUTPUT_COLUMNS].copy()


def collect_advanced_stats() -> None:
    """Derive and store advanced stats for each configured season."""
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

    derived = _derive_advanced_rows(raw)
    n_rows = upsert_dataframe(conn, "advanced_stats", derived, OUTPUT_COLUMNS)
    print(f"Upserted {n_rows} advanced_stats rows.")

    conn.close()
    print("Advanced stat collection complete.")


if __name__ == "__main__":
    collect_advanced_stats()
