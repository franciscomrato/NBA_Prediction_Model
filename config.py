"""Central configuration for the NBA prop prediction pipeline."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

def _season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _default_seasons() -> list[str]:
    """Default to all modern NBA seasons available in common historical datasets."""
    first_start_year = int(os.getenv("FIRST_SEASON_START_YEAR", "1946"))
    today = date.today()
    latest_start_year = today.year if today.month >= 7 else today.year - 1
    return [_season_label(year) for year in range(first_start_year, latest_start_year + 1)]


# Seasons to collect (NBA season string format).
# Override with env var SEASONS, e.g. SEASONS=2021-22,2022-23,2023-24
_seasons_env = os.getenv("SEASONS")
SEASONS = (
    [s.strip() for s in _seasons_env.split(",") if s.strip()]
    if _seasons_env
    else _default_seasons()
)

# Props to model
PROPS = ["points", "rebounds", "assists"]

# Prop name -> raw game log target column
PROP_COLUMN_MAP = {
    "points": "pts",
    "rebounds": "reb",
    "assists": "ast",
}

# Prop name -> odds-provider market key
ODDS_MARKET_MAP = {
    "points": "player_points_over_under",
    "rebounds": "player_rebounds_over_under",
    "assists": "player_assists_over_under",
}

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "nba_props.db"
MODELS_DIR = BASE_DIR / "models" / "results"
FREE_DATA_DIR = Path(os.getenv("FREE_DATA_DIR", str(DATA_DIR / "external")))
FREE_DATA_PLAYER_STATS_FILE = os.getenv("FREE_DATA_PLAYER_STATS_FILE")
FREE_DATA_GAMES_FILE = os.getenv("FREE_DATA_GAMES_FILE")
FREE_DATA_ARCHIVE_PATH = os.getenv(
    "FREE_DATA_ARCHIVE_PATH",
    str(Path.home() / "Downloads" / "archive.zip"),
)

# Optional odds API config (not required for stat-only model training)
ODDS_API_KEY = os.getenv("PROP_ODDS_API_KEY") or os.getenv("ODDS_API_KEY")
ODDS_API_BASE = os.getenv("PROP_ODDS_API_BASE", "https://api.prop-odds.com/beta")
ODDS_SPORT = "nba"
ODDS_TOTAL_MARKET = "total_over_under"
ODDS_TIMEZONE = "America/New_York"
# Prop_Odds historical market coverage starts in 2023.
ODDS_HISTORY_START_DATE = "2023-03-19"
ODDS_BOOKMAKERS = ["draftkings", "fanduel", "betmgm", "caesars"]
HTTP_TIMEOUT_SECONDS = 30

# Feature windows and filters
ROLLING_WINDOWS = [5, 10, 20]
MIN_MINUTES = 20
MIN_GAMES_FOR_ROW = 5

# Chronological train/validation/test split configuration
SPLIT_TRAIN_RATIO = 0.70
SPLIT_VAL_RATIO = 0.20
SPLIT_TEST_RATIO = 0.10
SPLIT_RANDOM_SEED = 42

# Collection throttling (seconds)
SLEEP_PLAYER_GAMELOG = 1.0
SLEEP_LEAGUE_DASH = 2.0
SLEEP_RETRY = 5.0

def ensure_directories() -> None:
    """Create required local directories if they do not exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FREE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
