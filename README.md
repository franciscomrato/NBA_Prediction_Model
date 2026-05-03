# NBA Stat Predictor (Free Data, No Odds Required)

This project predicts NBA player **points**, **rebounds**, and **assists** from historical game data.

It does **not** require sportsbook odds for training.

Full developer guide:
- [NBA_Prop_Predictor_Documentation.md](NBA_Prop_Predictor_Documentation.md)

## Today's Predictions (Live CLI)

After training the models, you can predict tonight's games directly from the terminal:

```bash
.venv/bin/python -m today.cli
```

This will:
1. Fetch today's NBA game schedule from the NBA's static season schedule JSON (covers regular season, play-in, and playoffs)
2. Fetch current-season player game logs, team stats, and rosters from stats.nba.com (no key needed)
3. Build all 43 model features for each active player, including a predicted-minutes estimate from the hurdle minutes model (series-aware)
4. Run the trained LightGBM models (quantile regression, α=0.55) to predict points, rebounds, and assists
5. Show a table of predictions alongside sportsbook prop lines (if `THE_ODDS_API_KEY` is configured)

**Prop lines** are fetched from [The-Odds-API](https://the-odds-api.com) (free tier, 500 requests/month, email signup only). Add your key to `.env`:

```
THE_ODDS_API_KEY=your_key_here
```

Without the key the CLI still runs — predictions are shown and prop lines display as `---`.

The table output looks like:

```
══════════════════════════════════════════════════════════════════
  Orlando Magic  @  Philadelphia 76ers   [7:00 pm ET]
══════════════════════════════════════════════════════════════════
                           ── PTS ──           ── REB ──           ── AST ──
Player                  Tm   Pred  Line  Edge   Pred  Line  Edge   Pred  Line  Edge
────────────────────────────────────────────────────────────────────────────────────
Tyrese Maxey           PHI   19.1  19.5  -0.4    3.2   3.0  +0.2    4.8   4.5  +0.3
Joel Embiid            PHI   23.2  24.5  -1.3    6.1   6.5  -0.4    3.3   3.5  -0.2
...
```

Edge = model prediction minus sportsbook line. Positive = model predicts the player goes over.

## What It Does

- Loads historical player/game CSV data into SQLite.
- Derives:
  - `raw_game_logs`
  - `advanced_stats` (from raw logs)
  - `team_stats` (from raw logs)
  - `player_positions` (heuristic inference)
- Builds feature datasets and trains benchmark regressors:
  - `ridge`
  - `lasso`
  - `random_forest`
  - `xgboost` (optional, if installed)
  - `lightgbm` (optional, if installed and OpenMP works)

## Data Input (Automatic)

Default behavior when you run the pipeline:

1. It looks for CSVs under `data/external/`.
2. If no CSVs exist there, it tries to auto-extract an archive from:
   - `~/Downloads/archive.zip` (default)
   - other recent zip files in `~/Downloads/` as fallback.

So with your setup (`archive.zip` in Downloads), running `python pipeline.py` should just work.

## Supported CSV Layouts

Works with common historical NBA dumps, including:

- `PlayerStatistics.csv` + `Games.csv` (Kaggle historical dataset format)
- `games_details.csv` + `games.csv`
- box-score style player-game CSVs

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Full run (collection + feature build + training):

```bash
python pipeline.py
```

Training only from existing database:

```bash
python pipeline.py --skip-collection
```

## Environment Variables

No API key is required for core training or for the live predictions CLI.

Useful optional overrides:

```bash
# Free data paths (training pipeline)
FREE_DATA_DIR=/path/to/csv_folder
FREE_DATA_ARCHIVE_PATH=~/Downloads/archive.zip
FREE_DATA_PLAYER_STATS_FILE=/path/player1.csv,/path/player2.csv
FREE_DATA_GAMES_FILE=/path/games.csv

# Season override (comma-separated)
SEASONS=2021-22,2022-23,2023-24

# Optional: change first season when SEASONS is not set
FIRST_SEASON_START_YEAR=1946

# Optional: prop lines in today's CLI (the-odds-api.com free tier)
THE_ODDS_API_KEY=your_key_here
```

## Current Defaults

- Seasons: all seasons from `FIRST_SEASON_START_YEAR` (default `2018`) through the current NBA season.
- Split: **chronological 70% train / 20% validation / 10% test** (oldest data trains, most recent data tests — no temporal leakage).
- Minimum minutes filter: `min >= 20`.
- Minimum games in-season for training rows: `games_played_this_season >= 5`.
- Playoff rows are up-weighted 16× during training to counteract class imbalance (~16:1 regular season to playoff ratio).
- Stat models use **quantile regression (α = 0.55)** to counteract the regression-to-mean underprediction bias on high-performing players.

## Outputs

- Database: `data/nba_props.db`
- Datasets:
  - `data/master_dataset.parquet`
  - `data/points_dataset.parquet`
  - `data/rebounds_dataset.parquet`
  - `data/assists_dataset.parquet`
- Models/results:
  - `models/results/minutes/lightgbm.pkl` — hurdle minutes model (play classifier + conditional regressor + Q20/Q50/Q80 quantile heads)
  - `models/results/minutes/feature_cols.json` — ordered feature list for the minutes model
  - `models/results/{prop}/lightgbm.pkl` — stat prediction model per prop
  - `models/results/{prop}/lightgbm_feature_importance.csv`
  - `models/results/benchmark_results.csv`

## Notes

- Tree models are runtime-capped on very large datasets to keep full-history runs practical.
- `xgboost` and `lightgbm` are optional. If unavailable, training continues with available models.
- On macOS, LightGBM may require OpenMP:

```bash
brew install libomp
```
