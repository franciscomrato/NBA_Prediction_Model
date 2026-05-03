"""Derive historical absence proxies from game logs."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from collection.utils import setup_logging, upsert_dataframe
from config import DB_PATH, ensure_directories


OUTPUT_COLUMNS = [
    "game_id",
    "team_id",
    "season",
    "absent_player_ids_json",
    "n_absent",
]


def collect_injury_proxies() -> None:
    """
    Derive teammate absences by comparing season roster vs game roster.
    This acts as a practical proxy for injury/rest/suspension availability.
    """
    setup_logging()
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)

    logs = pd.read_sql_query(
        """
        SELECT game_id, team_id, season, player_id
        FROM raw_game_logs
        """,
        conn,
    )
    if logs.empty:
        print("No raw game logs found. Skipping injury proxy derivation.")
        conn.close()
        return

    season_roster = (
        logs.groupby(["team_id", "season"])["player_id"]
        .apply(lambda s: set(s.tolist()))
        .to_dict()
    )
    game_roster = (
        logs.groupby(["game_id", "team_id", "season"])["player_id"]
        .apply(lambda s: set(s.tolist()))
        .reset_index(name="present_players")
    )

    rows: list[dict[str, object]] = []
    for _, row in game_roster.iterrows():
        key = (int(row["team_id"]), row["season"])
        full_roster = season_roster.get(key, set())
        present = row["present_players"]
        absent = sorted(full_roster - present)

        rows.append(
            {
                "game_id": row["game_id"],
                "team_id": int(row["team_id"]),
                "season": row["season"],
                "absent_player_ids_json": json.dumps(absent),
                "n_absent": len(absent),
            }
        )

    out_df = pd.DataFrame(rows)
    upsert_dataframe(conn, "injury_proxies", out_df, OUTPUT_COLUMNS)
    conn.close()
    print(f"Derived injury proxies for {len(out_df)} team-game rows.")


if __name__ == "__main__":
    collect_injury_proxies()
