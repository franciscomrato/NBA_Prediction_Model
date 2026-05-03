"""SQLite schema management."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import DB_PATH, ensure_directories


def create_tables() -> None:
    """Create all required tables and indexes."""
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.executescript(
        """
        -- ============================================================
        -- Raw player game logs (one row per player per game)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS raw_game_logs (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id                 TEXT NOT NULL,
            game_date               TEXT NOT NULL,
            season                  TEXT NOT NULL,
            player_id               INTEGER NOT NULL,
            player_name             TEXT NOT NULL,
            team_id                 INTEGER NOT NULL,
            team_abbreviation       TEXT NOT NULL,
            opponent_team_abbr      TEXT NOT NULL,
            home_away               TEXT NOT NULL,      -- 'H' or 'A'
            min                     REAL,
            pts                     INTEGER,
            reb                     INTEGER,
            ast                     INTEGER,
            stl                     INTEGER,
            blk                     INTEGER,
            tov                     INTEGER,
            fgm                     INTEGER,
            fga                     INTEGER,
            fg3m                    INTEGER,
            fg3a                    INTEGER,
            ftm                     INTEGER,
            fta                     INTEGER,
            plus_minus              INTEGER,
            wl                      TEXT,
            UNIQUE(game_id, player_id)
        );

        -- ============================================================
        -- Season-level advanced stats per player
        -- ============================================================
        CREATE TABLE IF NOT EXISTS advanced_stats (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            player_id               INTEGER NOT NULL,
            player_name             TEXT NOT NULL,
            season                  TEXT NOT NULL,
            team_id                 INTEGER NOT NULL,
            gp                      INTEGER,
            min_per_game            REAL,
            usg_pct                 REAL,
            ts_pct                  REAL,
            net_rating              REAL,
            ast_pct                 REAL,
            reb_pct                 REAL,
            oreb_pct                REAL,
            dreb_pct                REAL,
            ast_to                  REAL,
            pct_fga_3pt             REAL,
            pts_per_game            REAL,
            reb_per_game            REAL,
            ast_per_game            REAL,
            UNIQUE(player_id, season)
        );

        -- ============================================================
        -- Team season stats (pace, ratings)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS team_stats (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            team_id                 INTEGER NOT NULL,
            team_abbreviation       TEXT NOT NULL,
            season                  TEXT NOT NULL,
            pace                    REAL,
            off_rating              REAL,
            def_rating              REAL,
            pts_allowed_per_game    REAL,
            opp_efg_pct             REAL,
            UNIQUE(team_id, season)
        );

        -- ============================================================
        -- Player position data
        -- ============================================================
        CREATE TABLE IF NOT EXISTS player_positions (
            player_id               INTEGER PRIMARY KEY,
            player_name             TEXT NOT NULL,
            position_raw            TEXT,
            position_group          TEXT
        );

        -- ============================================================
        -- Historical odds / prop lines
        -- ============================================================
        CREATE TABLE IF NOT EXISTS odds (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id                 TEXT NOT NULL,
            game_date               TEXT NOT NULL,
            player_id               INTEGER NOT NULL,
            player_name_raw         TEXT NOT NULL,
            prop_type               TEXT NOT NULL,
            line                    REAL NOT NULL,
            over_price              REAL,
            under_price             REAL,
            bookmaker               TEXT NOT NULL,
            retrieved_at            TEXT NOT NULL,
            UNIQUE(game_id, player_id, prop_type, bookmaker)
        );

        -- ============================================================
        -- Consensus odds (averaged across bookmakers)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS odds_consensus (
            game_id                 TEXT NOT NULL,
            player_id               INTEGER NOT NULL,
            prop_type               TEXT NOT NULL,
            consensus_line          REAL NOT NULL,
            n_books                 INTEGER,
            PRIMARY KEY (game_id, player_id, prop_type)
        );

        -- ============================================================
        -- Game total market (pace proxy feature)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS game_totals (
            id                      INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id                 TEXT NOT NULL,
            game_date               TEXT NOT NULL,
            line                    REAL NOT NULL,
            over_price              REAL,
            under_price             REAL,
            bookmaker               TEXT NOT NULL,
            retrieved_at            TEXT NOT NULL,
            UNIQUE(game_id, bookmaker)
        );

        CREATE TABLE IF NOT EXISTS game_totals_consensus (
            game_id                 TEXT PRIMARY KEY,
            game_total_line         REAL NOT NULL,
            n_books                 INTEGER
        );

        -- ============================================================
        -- Optional derived injury/absence proxy table
        -- ============================================================
        CREATE TABLE IF NOT EXISTS injury_proxies (
            game_id                 TEXT NOT NULL,
            team_id                 INTEGER NOT NULL,
            season                  TEXT NOT NULL,
            absent_player_ids_json  TEXT NOT NULL,
            n_absent                INTEGER NOT NULL,
            PRIMARY KEY (game_id, team_id)
        );
        """
    )

    cur.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_gamelogs_player_date
            ON raw_game_logs(player_id, game_date);
        CREATE INDEX IF NOT EXISTS idx_gamelogs_game
            ON raw_game_logs(game_id);
        CREATE INDEX IF NOT EXISTS idx_gamelogs_team_date
            ON raw_game_logs(team_id, game_date);
        CREATE INDEX IF NOT EXISTS idx_odds_game_player
            ON odds(game_id, player_id, prop_type);
        CREATE INDEX IF NOT EXISTS idx_odds_game
            ON odds(game_id);
        CREATE INDEX IF NOT EXISTS idx_totals_game
            ON game_totals(game_id);
        """
    )

    conn.commit()
    conn.close()


if __name__ == "__main__":
    create_tables()
    print("Tables created successfully.")
