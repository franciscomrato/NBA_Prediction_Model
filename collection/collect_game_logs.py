"""Collect player-level NBA regular-season game logs from free local datasets."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from collection.free_data import OUTPUT_COLUMNS, iter_free_raw_game_logs
from collection.utils import setup_logging, upsert_dataframe
from config import DB_PATH, SEASONS, ensure_directories


def collect_game_logs() -> None:
    """Collect per-game logs from free source CSV files for configured seasons."""
    setup_logging()
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)
    print("\nCollecting game logs from free local data files...")
    conn.execute("DELETE FROM raw_game_logs")
    conn.commit()

    total_rows = 0
    season_counts: dict[str, int] = {}
    for chunk in iter_free_raw_game_logs(SEASONS):
        inserted = upsert_dataframe(conn, "raw_game_logs", chunk, OUTPUT_COLUMNS)
        total_rows += inserted
        for season, n_rows in chunk.groupby("season").size().items():
            season_counts[season] = season_counts.get(season, 0) + int(n_rows)
        print(f"  Upserted {inserted:,} row(s) this chunk ({total_rows:,} cumulative).")

    if total_rows == 0:
        raise ValueError(
            "No rows found for configured seasons in free data source. "
            "Check FREE_DATA_DIR / FREE_DATA_PLAYER_STATS_FILE."
        )

    for season in sorted(season_counts):
        print(f"  Prepared {season_counts[season]:,} rows for {season}.")

    conn.close()
    print(f"Game log collection complete. Upserted {total_rows} rows this run.")


if __name__ == "__main__":
    collect_game_logs()
