# NBA Stat Predictor - Developer Documentation

This document explains the current codebase end-to-end so a new developer can run, debug, and extend the project confidently.

## 1. What This Project Does

The system predicts **raw player game stats** (continuous regression targets):

- `points` (`pts`)
- `rebounds` (`reb`)
- `assists` (`ast`)

It does **not** require sportsbook lines for core model training. Odds collection exists as an optional path, but training features are built from historical game/team/player context.

## 2. High-Level Architecture

Pipeline stages:

1. Create database tables
2. Collect and normalize raw player-game logs from free CSV sources (regular season + playoffs + play-in)
3. Derive season-level advanced player stats from raw logs
4. Derive season-level team context stats and inferred player positions
5. Assemble player-game feature matrix (min ≥ 20, seasons from 2018-19 onwards)
6. Train the minutes hurdle model (separate dataset: min ≥ 1, all players)
7. Add `pred_min` column to the master dataset — **actual minutes** are used here during training so the stat models learn the true relationship between playing time and production; the hurdle model is used only at inference time
8. Build one dataset per target prop (43 features including `pred_min`)
9. Train stat models with quantile regression (α = 0.55) and 16× playoff weighting
10. Save model artifacts and benchmark CSV

Main entrypoint: [pipeline.py](pipeline.py)

## 3. Repository Map

- [config.py](config.py): Global config and env parsing
- [db/schema.py](db/schema.py): SQLite schema and indexes
- `collection/`
  - [collect_game_logs.py](collection/collect_game_logs.py)
  - [free_data.py](collection/free_data.py)
  - [collect_advanced_stats.py](collection/collect_advanced_stats.py)
  - [collect_team_stats.py](collection/collect_team_stats.py)
  - [collect_injuries.py](collection/collect_injuries.py)
  - [collect_odds.py](collection/collect_odds.py)
  - [utils.py](collection/utils.py)
- `features/`
  - [rolling.py](features/rolling.py)
  - [context.py](features/context.py)
  - [lineup.py](features/lineup.py)
  - [matchup.py](features/matchup.py)
  - [series.py](features/series.py) — playoff series-scoped features
  - [assemble.py](features/assemble.py)
- `models/`
  - [train.py](models/train.py)
  - [train_minutes.py](models/train_minutes.py) — hurdle minutes model
  - [evaluate.py](models/evaluate.py)
  - [gambling_eval.py](models/gambling_eval.py)

## 4. Configuration and Runtime Controls

All central configuration is in [config.py](config.py).

### 4.1 Season configuration

- `SEASONS` is computed from env var `SEASONS` (comma-separated) if set.
- Otherwise it defaults to all seasons from `FIRST_SEASON_START_YEAR` (default `1946`) through current season.

Current season determination:

- If month >= July, season start = current year.
- Else season start = current year - 1.

### 4.2 Core modeling config

- `PROPS = ["points", "rebounds", "assists"]`
- `MIN_MINUTES = 20` — only rows where the player played ≥ 20 minutes enter the main stat models
- `MIN_GAMES_FOR_ROW = 5` — rows are dropped until a player has played at least 5 games that season
- Chronological split (oldest → newest):
  - `SPLIT_TRAIN_RATIO = 0.70`
  - `SPLIT_VAL_RATIO = 0.20`
  - `SPLIT_TEST_RATIO = 0.10`
  - `SPLIT_RANDOM_SEED = 42` (used only by the holdout-season variant)

### 4.3 Free data input config

- `FREE_DATA_DIR` default: `data/external`
- `FREE_DATA_ARCHIVE_PATH` default: `~/Downloads/archive.zip`
- Optional explicit files:
  - `FREE_DATA_PLAYER_STATS_FILE`
  - `FREE_DATA_GAMES_FILE`

### 4.4 Optional odds config

Used only when `--collect-odds` is passed:

- `PROP_ODDS_API_KEY` or `ODDS_API_KEY`
- `ODDS_API_BASE`, `ODDS_BOOKMAKERS`, etc.

## 5. Database Schema and Table Responsibilities

Schema is defined in [db/schema.py](db/schema.py).

### 5.1 Core training tables

- `raw_game_logs`: one row per player per game (`UNIQUE(game_id, player_id)`)
- `advanced_stats`: one row per player per season (`UNIQUE(player_id, season)`)
- `team_stats`: one row per team per season (`UNIQUE(team_id, season)`)
- `player_positions`: one row per player (`PRIMARY KEY(player_id)`)

### 5.2 Optional/auxiliary tables

- `injury_proxies`: derived absence proxy per team-game
- `odds`, `odds_consensus`: optional prop lines
- `game_totals`, `game_totals_consensus`: optional totals markets

### 5.3 Important indexes

- `raw_game_logs(player_id, game_date)`
- `raw_game_logs(game_id)`
- `raw_game_logs(team_id, game_date)`
- odds/totals indexes for fast optional joins

## 6. Collection Layer

### 6.1 `collect_game_logs.py`

File: [collection/collect_game_logs.py](collection/collect_game_logs.py)

Behavior:

1. Ensures directories and opens SQLite.
2. Deletes existing `raw_game_logs` table contents (full refresh).
3. Streams normalized chunks from `iter_free_raw_game_logs(SEASONS)`.
4. Upserts each chunk into `raw_game_logs`.
5. Prints per-chunk and per-season counts.

### 6.2 `free_data.py` normalization engine

File: [collection/free_data.py](collection/free_data.py)

This is the critical ingestion/standardization module.

#### 6.2.1 Input discovery

- If explicit env file paths are provided, they are used directly.
- Otherwise:
  - Discover CSVs in `FREE_DATA_DIR`.
  - If none exist, auto-extract a zip archive.
  - Archive candidates:
    - `FREE_DATA_ARCHIVE_PATH` (default `~/Downloads/archive.zip`)
    - common names in `~/Downloads`
    - most recent `~/Downloads/*.zip`

#### 6.2.2 Schema-flexible column matching

`_pick_col` and `_series_or_nan` canonicalize column names by stripping punctuation/case.

Examples of accepted variants:

- `personId`, `player_id`, `playerId`
- `gameDateTimeEst`, `game_date`, `date`
- `fieldGoalsAttempted`, `fga`

#### 6.2.3 Row normalization details

`_normalize_game_rows(...)`:

- Creates canonical output columns used by `raw_game_logs`.
- Handles missing `team_id` by inferring from game home/away map.
- Filters to **regular season, playoffs, and play-in** rows when season-type column exists (all competitive games are retained to give the model full playoff context).
- Builds:
  - `home_away` from flags or matchup text
  - `wl` from explicit result, win flag, or plus/minus fallback
  - `opponent_team_id` via game map and team-pair inference
  - `team_abbreviation` and `opponent_team_abbr` via known map + source data
- Parses and normalizes season in vectorized mode (`_coerce_season_series`) for speed.
- Drops invalid rows missing key identifiers.
- Enforces uniqueness by `(game_id, player_id)`.

#### 6.2.4 Performance/scalability choices

- CSV files are streamed in chunks (`chunk_size=200000` by default).
- Each chunk is normalized and yielded immediately.
- No requirement to hold full raw CSV in memory.

### 6.3 `collect_advanced_stats.py`

File: [collection/collect_advanced_stats.py](collection/collect_advanced_stats.py)

This script derives season-level player advanced metrics from `raw_game_logs`.

Key formulas:

- `usage_actions = fga + 0.44*fta + tov`
- `usg_pct`: average player share of team usage actions * 100
- `reb_pct`: average share of team rebounds * 100
- `ast_pct`: average share of team FGM assisted * 100
- `ts_pct = pts / (2*(fga + 0.44*fta))`
- `oreb_pct = reb_pct * 0.35` (heuristic split)
- `dreb_pct = reb_pct * 0.65`
- `ast_to = ast / tov` (or ast if tov is 0)

It keeps one row per `(player_id, season)` choosing the team segment with best coverage (handles traded players).

### 6.4 `collect_team_stats.py`

File: [collection/collect_team_stats.py](collection/collect_team_stats.py)

Derives team season context from player logs.

Possession proxy:

- `team_poss_proxy = team_fga + 0.44*team_fta + team_tov`

Team metrics:

- `pace`: mean of team/opp possession proxies
- `off_rating = 100 * points / possessions`
- `def_rating = 100 * opp_points / opp_possessions`
- `opp_efg_pct = (opp_fgm + 0.5*opp_fg3m) / opp_fga`
- `pts_allowed_per_game = mean opp points`

Also updates `player_positions` using simple heuristics from long-run player averages:

- High assists -> Guard
- High rebounds + low assists -> Center
- Else Forward (with one hybrid branch)

### 6.5 `collect_injuries.py` (optional)

File: [collection/collect_injuries.py](collection/collect_injuries.py)

Builds an absence proxy table by comparing:

- season roster for `(team, season)` vs
- players present in each `(game, team)` row set

Stores absent player IDs as JSON and count `n_absent`.

### 6.6 `collect_odds.py` (optional)

File: [collection/collect_odds.py](collection/collect_odds.py)

This path is optional and requires API key.

Responsibilities:

- Retrieve historical games from provider API.
- Map provider games to internal `game_id` by normalized team matchups/date.
- Retrieve player prop markets and total markets.
- Resolve player names to IDs using fuzzy matching against local game-log players.
- Upsert `odds` and `game_totals`, then refresh consensus tables.

This script does not currently feed core model features unless you extend `features/assemble.py` to join these tables.

## 7. Utility Helpers

File: [collection/utils.py](collection/utils.py)

Important helpers:

- `parse_nba_minutes`: converts `MM:SS` or numeric to decimal minutes.
- `split_matchup`: parses `LAL vs. BOS` / `LAL @ BOS`.
- `normalise_name` and `fuzzy_lookup`: robust name matching.
- `upsert_dataframe`:
  - uses `INSERT OR REPLACE`
  - converts missing values to `None`
  - writes in batches of 50k rows for speed/memory stability.

## 8. Feature Engineering Layer

### 8.1 `rolling.py`

File: [features/rolling.py](features/rolling.py)

For each player-season:

- `games_played_this_season`: prior game count (starts at 0)
- `roll5/10/20_{stat}` for `pts`, `reb`, `ast`, `min`
- `roll5_std_{stat}` for short-term volatility
- `season_avg_{stat}`

All rolling stats use `shift(1)` to avoid same-game leakage.

### 8.2 `context.py`

File: [features/context.py](features/context.py)

Adds scheduling features:

- `days_rest` (capped at 7, first game defaults to 7)
- `is_back_to_back` (computed but excluded from `COMMON_FEATURES` — zero importance, signal already captured by `days_rest`)
- `is_second_of_b2b` (same as back-to-back flag)
- `is_home`
- `games_in_last_7_days`
- `days_into_season`
- `is_playoffs` — derived from the NBA game_id prefix: IDs starting with `4` = playoffs, `5` = play-in tournament, `2` = regular season. This is more reliable than calendar-date heuristics, which break in shortened COVID seasons.

### 8.3 `lineup.py`

File: [features/lineup.py](features/lineup.py)

Builds teammate-availability/context features:

- `n_teammates_absent`
- `star_absent` (highest points-average player absent)
- `pg_absent` (highest assists guard absent, fallback to team if no guards)
- `team_pts_pg_available` (sum of expected teammate scoring baselines)

Player scoring baseline priority:

1. `advanced_stats.pts_per_game`
2. fallback to game-log average points

### 8.5 `series.py`

File: [features/series.py](features/series.py)

Playoff-series-scoped features derived entirely from the NBA game_id (format `4SSRRMMG`: SS=season, RR=round, MM=matchup within round, G=game number). This allows the module to reconstruct series identity without any external data source.

**Player-level:**

- `prev_game_min_same_series` — minutes in the previous game of this specific series matchup
- `avg_min_in_current_series` — running mean of player minutes so far in this series
- `min_last_playoff_game` — most recent playoff game minutes for the player (any prior series); forward-filled so regular-season rows inherit the latest playoff value

**Team-level** (one row per team per game, reconstructed from player pts sums):

- `series_lead` — team wins minus losses entering this game
- `is_elimination_game` — 1 if either side has 3 wins entering this game
- `prev_game_margin` — team pts minus opp pts in the previous series game

For non-playoff rows all series features are set to 0 (flags) or NaN (continuous) so the model can still train on the full season without leaking playoff context.

At **inference time**, `build_series_state_for_today` reconstructs the series state by querying prior games with matching `(round, matchup)` from the live `all_logs` DataFrame, without needing a `season` column (season is derived from game_id digits).

### 8.4 `matchup.py`

File: [features/matchup.py](features/matchup.py)

`compute_matchup_features(...)`:

- Ensures `opp_team_id` exists from opponent abbreviation + season mapping.
- Joins opponent team stats from same season.
- Falls back to prior season opponent stats if current season missing.
- Emits:
  - `opp_pace`
  - `opp_def_rating`
  - `opp_pts_allowed_pg`
  - `used_prior_season_team_stats`

`compute_dvp(...)`:

- Computes defense-vs-position rolling allowed stats with no same-game leakage.
- Outputs:
  - `dvp_pts`, `dvp_reb`, `dvp_ast`
  - `dvp_n_games`

## 9. Dataset Assembly Layer

File: [features/assemble.py](features/assemble.py)

### 9.1 `assemble_dataset()`

Loads tables:

- `raw_game_logs` filtered by `min >= MIN_MINUTES`
- `advanced_stats`
- `team_stats`
- `player_positions`

Then applies feature modules in order:

1. rolling
2. context
3. lineup
4. matchup
5. dvp merge
6. prior-season advanced stat join
7. master filters

Writes `data/master_dataset.parquet`.

### 9.2 Prior-season join behavior

`join_prior_season_stats` maps each row season to `prior_season` and joins:

- `prior_usg_pct`
- `prior_ts_pct`
- `prior_ast_pct`
- `prior_reb_pct`
- `prior_min_per_game`

Missing values are imputed by position-group median, then global median.

### 9.3 Predicted minutes column (`pred_min`)

`pred_min` is used as a feature in all three stat models. It propagates load-shift effects — if a star sits out and a bench player is expected to play 32 minutes instead of their usual 18, the stat models see that directly rather than having to infer it from lineup flags alone.

**Training:** `add_predicted_minutes(master_df)` simply sets `pred_min = actual min` for every training row. This ensures the stat models learn the true relationship between playing time and production, without compounding prediction noise from a separate minutes model.

**Inference:** the `pred_min` slot is filled by the hurdle minutes model (`models/results/minutes/lightgbm.pkl`). DFF projected minutes are used if available; the hurdle model fills gaps and serves as the primary source when no external projection exists.

#### Minutes hurdle model

File: [models/train_minutes.py](models/train_minutes.py)

Trained on all players with **min ≥ 1** (no minimum-minutes filter). Architecture:

| Component | Role |
|---|---|
| **Play classifier** | `LGBMClassifier` predicting `P(min ≥ 5)` — the probability a player actually plays meaningful minutes |
| **Conditional regressor** | `LGBMRegressor` (L1 loss) predicting `E[log(min) \| min ≥ 5]` |
| **Quantile heads** | Three `LGBMRegressor(objective='quantile')` at α = 0.20, 0.50, 0.80 on `log(min \| played)` |

**Expected minutes = P(play) × exp(E[log min | play])**, clipped to [0, 48]. Monotone log transform preserves quantile ordering so `exp(Q_α(log min))` = `Q_α(min)` on the original scale.

Why the hurdle shape: minutes are zero-inflated in the playoffs. Deep bench players receive DNP-CDs while starters' minutes jump simultaneously. Modelling `P(play)` and `E[min | play]` separately matches this data-generating process.

The model uses **27 features**, including the new series-scoped recency features from `features/series.py`, and treats `player_id` as a native LightGBM categorical so per-player baselines are learned directly rather than approximated via `prior_min_per_game`. No sklearn preprocessing (scaling/imputation) is applied — LightGBM handles NaN natively and does not benefit from scaling.

Playoff rows are up-weighted to ~50% effective training mass (same as the stat models' 16× approach but computed dynamically from the actual playoff/RS ratio).

### 9.4 Prop dataset creation

`create_prop_datasets(...)`:

- Uses shared feature list `COMMON_FEATURES` (43 features including `pred_min`).
- Builds one dataset each for points, rebounds, assists.
- Drops rows with null target or required features.
- Writes:
  - `data/points_dataset.parquet`
  - `data/rebounds_dataset.parquet`
  - `data/assists_dataset.parquet`

### 9.5 Split strategies

Two split functions are available in `features/assemble.py`:

**`split_dataset(...)`** — used by the main pipeline. **Chronological split** — rows are sorted by `game_date` and sliced:

- Oldest 70% → train
- Next 20% → val (early stopping)
- Most recent 10% → test

This prevents temporal leakage: the model is always trained on historical data and evaluated on games that occurred after the training window.

**`split_dataset_holdout_season(X, y, meta, holdout_season, val_ratio=0.20)`** — used by the gambling evaluation. Holds one full NBA season out as a clean test set:

- All rows from `holdout_season` → test (e.g. `"2021-22"`)
- Remaining rows randomly split → 80% train / 20% val

Use this whenever you need an out-of-sample evaluation on a specific known season.

## 10. Model Training Layer

File: [models/train.py](models/train.py)

The pipeline uses a single model: **LightGBM**. This decision was made after a benchmarking phase comparing Ridge, Lasso, Random Forest, XGBoost, and LightGBM across MAE, RMSE, and real-season gambling P&L. LightGBM achieved the best MAE on all three props and positive P&L in the gambling evaluation (the only model to do so alongside XGBoost, with better accuracy metrics).

### 10.1 Preprocessing

A `ColumnTransformer` preprocessor is built by `_build_preprocessor(feature_columns)`:

- Numeric columns:
  - median imputation
  - standard scaling (note: scaling has no effect on LightGBM splits but is retained for pipeline consistency)
- Boolean columns (`BOOL_FEATURES`):
  - most-frequent imputation (no scaling)

`BOOL_FEATURES = ["is_home", "star_absent", "pg_absent", "is_playoffs"]`

`is_back_to_back` and `is_first_season` were removed after feature importance analysis showed zero importance across all three models in every training run. `is_back_to_back` is redundant with `days_rest`; `is_first_season` is redundant with the `prior_*` columns being NaN/imputed.

### 10.2 Model configuration

```python
MODEL = LGBMRegressor(
    objective="quantile",
    alpha=0.55,
    n_estimators=500,
    learning_rate=0.05,
    max_depth=6,
    num_leaves=40,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    early_stopping_rounds=50,
    eval_metric="quantile",
    random_state=42,
    verbose=-1,
)
```

**Quantile regression (α = 0.55):** The model predicts the 55th percentile of the conditional distribution rather than the mean. This counteracts regression-to-the-mean underprediction for high-performing players. Stars have higher game-to-game variance, so they receive a larger absolute upward shift than role players. A conservative α = 0.55 is used to minimise distortion for lower-stat players who are already near or above the population mean.

Early stopping uses the validation set; the best iteration is selected automatically.

### 10.3 Playoff sample weighting

Playoff games make up roughly 1/16th of all rows in the training data. Without correction, the model barely learns from playoff games and systematically underpredicts during the postseason.

`PLAYOFF_SAMPLE_WEIGHT = 16` is applied to all playoff rows during training:

```python
train_weights = X_train["is_playoffs"].map({1: 16, 0: 1}).fillna(1)
estimator.fit(X_train_t, y_train, sample_weight=train_weights, ...)
```

This makes each playoff row count as much as 16 regular-season rows, giving the model an equal view of both contexts.

### 10.4 Runtime caps

To keep full-history runs (75+ seasons) practical, `_subsample_for_runtime(...)` caps:

- Training data: max 150,000 rows (random sample, seed 42)
- Validation data: max 75,000 rows (for early stopping eval set)

Evaluation metrics are always computed on the **full** val/test splits regardless.

### 10.5 `_fit_model(...)`

`_fit_model(preprocessor, X_train, y_train, X_val, y_val)` is the single training entry point:

1. Clones the preprocessor and model to avoid state bleed between runs.
2. Fits the preprocessor on train, transforms both train and val.
3. Calls `estimator.fit(..., eval_set=[(X_val_t, y_val)])` for early stopping.
4. Returns a `sklearn.pipeline.Pipeline` with steps `["preprocessor", "lightgbm"]`.

### 10.6 Outputs per prop

- Model pickle: `models/results/{prop}/lightgbm.pkl`
- Feature importance CSV: `models/results/{prop}/lightgbm_feature_importance.csv`
- Benchmark row in results DataFrame

## 11. Evaluation Layer

File: [models/evaluate.py](models/evaluate.py)

Metrics:

- `mae`
- `rmse`

`save_results(...)` writes:

- `models/results/benchmark_results.csv`

and prints per-prop sorted summary by `test_mae`.

## 12. Gambling Evaluation

File: [models/gambling_eval.py](models/gambling_eval.py)

This script provides a real-money proxy evaluation independent of MAE/RMSE. It trains LightGBM on every season **except** a chosen holdout (default: `2021-22`), predicts on that season, joins predictions with real sportsbook prop lines, and simulates flat 1-unit bets.

**Why this matters:** a model with low MAE does not guarantee profitability. The gambling eval confirms the model's predictions carry enough edge to beat the bookmaker juice.

### 12.1 Odds data source

Lines are sourced from the public dataset [VinceDiR/Prop_Betting_Regression_Project](https://github.com/VinceDiR/Prop_Betting_Regression_Project) (`betting_data.csv`), which contains BettingPros points prop lines for the 2021-22 NBA season with actual game results. The file is downloaded automatically on first run and cached to `data/betting_data_2021_22.csv`.

Coverage: **October 2021 – January 2022** (approximately half-season), **points prop only**.

### 12.2 Training split

Uses `split_dataset_holdout_season` with `holdout_season="2021-22"`:

- Train/val: all seasons except 2021-22 (same runtime caps as standard training)
- Test: 2021-22 (matched against betting lines for P&L simulation)

### 12.3 Player/game matching

Predictions are joined to betting lines on three keys:

| Key | Source (predictions) | Source (betting CSV) |
|-----|---------------------|----------------------|
| `game_date_str` | `game_date` formatted as `YYYY-MM-DD` | `Date` |
| `fname_key` | First token of `player_name`, lowercase, periods stripped | `Name`, same normalisation |
| `team_norm` | `team_abbreviation` run through `_TEAM_NORM` map | `Team` run through same map |

`_TEAM_NORM` handles known mismatches between the betting CSV codes and NBA standard abbreviations (e.g. `NOR` → `NOP`, `GS` → `GSW`).

### 12.4 Bet simulation logic

`_simulate_bets(preds, lines, actuals, moneylines)`:

- `pred > line` → bet **over**
- `pred < line` → bet **under**
- `pred == line` → skip (no modelled edge)
- `actual == line` → push, excluded from P&L
- Win payout: `100 / |american_odds|` for negative lines (e.g. −115 → +0.87 units)
- Loss: −1 unit

### 12.5 Outputs

Printed to stdout: bets, wins, losses, win%, net units, ROI%.

Saved to `models/results_gambling/gambling_results.csv`.

Trained holdout models saved to `models/results_gambling/points/lightgbm.pkl` (separate from production models in `models/results/`).

### 12.6 Running it

```bash
python models/gambling_eval.py
```

The betting CSV is downloaded automatically. No API key required.

**Break-even win rate at −115 juice: ~53.5%**

## 13. End-to-End Pipeline Control

File: [pipeline.py](pipeline.py)

CLI flags:

- `--skip-collection`: reuse existing DB tables
- `--derive-injury-proxies`: run injury proxy derivation
- `--collect-odds`: run optional odds ingestion

Default `python pipeline.py` runs everything including data collection.

## 14. Data Artifacts You Should Expect

After a successful full pipeline run:

- `data/nba_props.db`
- `data/master_dataset.parquet`
- `data/points_dataset.parquet`
- `data/rebounds_dataset.parquet`
- `data/assists_dataset.parquet`
- `models/results/minutes/lightgbm.pkl` — `HurdleMinutesModel` (play classifier + conditional regressor + Q20/Q50/Q80 heads)
- `models/results/minutes/feature_cols.json` — ordered feature list for the minutes model
- `models/results/minutes/feature_importance.csv`
- `models/results/benchmark_results.csv` — 3 rows (one per prop)
- `models/results/{prop}/lightgbm.pkl` — quantile stat model per prop
- `models/results/{prop}/lightgbm_feature_importance.csv`

After running the gambling evaluation:

- `data/betting_data_2021_22.csv` — cached prop lines
- `models/results_gambling/gambling_results.csv` — P&L summary
- `models/results_gambling/points/lightgbm.pkl` — holdout-trained model (separate from production)

## 15. Operational Notes and Caveats

1. `collect_game_logs.py` currently does a full refresh (`DELETE FROM raw_game_logs`) each run.
2. Position labels are inferred heuristically, not sourced from official position datasets.
3. Advanced and team stats are derived approximations from box scores, not official tracking feeds.
4. Odds collection is optional and separate from default training features.
5. The default `split_dataset` is a **chronological** split — training data is always older than validation/test data. Use `split_dataset_holdout_season` when you need evaluation on a specific known season.
6. LightGBM requires OpenMP on macOS: `brew install libomp`.
7. The gambling evaluation data (`betting_data_2021_22.csv`) covers points props only (Oct 2021 – Jan 2022). It cannot be used to evaluate rebounds or assists models.
8. The quantile stat models (α = 0.55) predict slightly above the median. Reported MAE is marginally higher than a mean-regression baseline — this is expected and does not indicate degraded accuracy.

## 16. How to Run From Scratch

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pipeline.py
```

If you already have database tables and want only training:

```bash
python pipeline.py --skip-collection
```

To run the gambling evaluation (requires master dataset already assembled):

```bash
python models/gambling_eval.py
```

## 17. Extension Guide

### 18.1 Add a new target prop

Update:

- `config.PROPS`
- `config.PROP_COLUMN_MAP` (if needed by your downstream odds path)
- `features/assemble.py`:
  - `TARGET_MAP`
  - `TARGET_SUFFIX`
  - optionally `COMMON_FEATURES`

### 18.2 Add a new feature

1. Compute the feature in the appropriate module (`rolling`, `context`, `lineup`, `matchup`, or a new file).
2. Ensure the feature exists in the master dataframe before `create_prop_datasets`.
3. Add the feature name to `COMMON_FEATURES` in `features/assemble.py`.
4. Re-run pipeline and verify non-null coverage.

### 18.3 Replace or retune the model

The model is defined as the module-level `MODEL` constant in [models/train.py](models/train.py). To change it:

1. Replace the `LGBMRegressor(...)` definition with your new estimator.
2. If the new model does not support `eval_set`-style early stopping, update `_fit_model` accordingly.
3. If training on 1M+ rows is impractical, adjust `MAX_TRAIN_ROWS` and `MAX_VAL_ROWS`.
4. Re-run `python pipeline.py --skip-collection` and inspect benchmark output.
5. Optionally re-run `python models/gambling_eval.py` for a P&L sanity check.

## 18. Debugging Checklist

If something fails:

1. Verify data input presence:
   - `data/external/*.csv` OR `~/Downloads/archive.zip`
2. Run collection steps individually:
   - `python collection/collect_game_logs.py`
   - `python collection/collect_advanced_stats.py`
   - `python collection/collect_team_stats.py`
3. Check table counts in SQLite:
   - `raw_game_logs`, `advanced_stats`, `team_stats`, `player_positions`
4. Validate assembled dataset row count:
   - `python pipeline.py --skip-collection`
5. If LightGBM fails on macOS, install OpenMP: `brew install libomp`.
6. If `gambling_eval.py` reports zero matches, check that `team_abbreviation` values in the master dataset match the betting CSV codes. Add any missing entries to `_TEAM_NORM` in `models/gambling_eval.py`.

## 19. Live Game Prediction (`today/` module)

The `today/` module applies the trained models to **today's NBA games** in real time. It fetches all required data from free public APIs, builds the same 43 features used in training, and outputs predictions alongside sportsbook prop lines.

### 19.1 Architecture

```
cdn.nba.com (static schedule) ──► get_todays_games()    ─┐
  └─ fallback: nba_api.live CDN scoreboard               │
                                                         │
stats.nba.com ──► get_season_game_logs()                 │
              ──► get_team_stats()                        ├──► build_features_for_game()
              ──► get_player_season_stats()               │         │
              ──► get_team_roster()                      ─┘         │
                                                        series.py ──┤ (series state from prior games)
nba_props.db  ──► get_positions_from_db()                           ▼
models/results/minutes/lightgbm.pkl  ───────────────────────► pred_min (HurdleMinutesModel)
  └─ DFF projected minutes (if CSV present) override ──────────────┘
                                                                    │
                                                                    ▼
                                                               predict()
                                                                    │
                                                                    ▼
the-odds-api.com ──► get_todays_props()               cli.py display
```

### 19.2 File map

- [today/fetch.py](today/fetch.py) — all data fetching (schedule, stats, rosters)
- [today/features.py](today/features.py) — feature vector assembly for today's players
- [today/predict.py](today/predict.py) — loads trained `.pkl` models and runs inference
- [today/odds.py](today/odds.py) — fetches prop lines from The-Odds-API
- [today/cli.py](today/cli.py) — interactive terminal UI

### 19.3 Data sources

| Data | Source | Key required? |
|---|---|---|
| Today's game schedule (home/away, game ID) | NBA static season schedule JSON (`cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json`); falls back to `nba_api.live` CDN scoreboard | No |
| Season player game logs (rolling stats, schedule context) | `stats.nba.com/stats/leaguegamelog` | No |
| Team advanced stats (pace, off_rating, def_rating) | `stats.nba.com/stats/leaguedashteamstats` | No |
| Player season averages (pts, reb, ast, min per game) | `stats.nba.com/stats/leaguedashplayerstats` (Base) | No |
| Player advanced stats (usg%, ts%, ast%, reb%) | `stats.nba.com/stats/leaguedashplayerstats` (Advanced) | No |
| Active roster per team | `stats.nba.com/stats/commonteamroster` | No |
| Team abbreviations | `nba_api.stats.static.teams` (local, no network) | No |
| Player position groups | `data/nba_props.db` (pre-built from training pipeline) | No |
| Player prop lines + juice | [the-odds-api.com](https://the-odds-api.com) free tier (500 req/month) | Yes (`THE_ODDS_API_KEY` in `.env`) |

`stats.nba.com` requires specific HTTP headers (Origin, Referer, x-nba-stats headers). These are set globally in `today/fetch.py` via `_STATS_HEADERS` and applied to all direct requests calls.

### 19.4 Series state at inference

For playoff games, `build_series_state_for_today(all_logs, game)` in `features/series.py` reconstructs the series state without a `season` column in `all_logs`:

- Derives season string from game_id digits (`4SS...` → `"20SS-SS+1"`)
- Filters `all_logs` to prior games with matching round and matchup digits
- Aggregates per-team wins/losses and previous game margin
- Emits `series_lead`, `is_elimination_game`, `prev_game_margin` per side

`_player_series_features` in `today/features.py` then filters each player's game logs to the current series matchup (by round/matchup digits from game_id) and computes `prev_game_min_same_series`, `avg_min_in_current_series`, and `min_last_playoff_game`.

For non-playoff games, all series features default to 0 / NaN, matching the training convention.

### 19.5 Feature computation for today

`today/features.py:build_features_for_game(...)` builds one row per active player. It replicates the training feature pipeline but operates on live API data rather than the SQLite DB.

**Rolling and season stats** — from the player's game logs up to (but not including) today:
```python
player_logs = all_logs[all_logs["player_id"] == player_id]
player_logs = player_logs[player_logs["game_date"] < today.isoformat()]
```

**pts_allowed_per_game** — derived from the season game logs rather than the API, to avoid an extra endpoint call:
```python
# For each game: team A pts allowed = team B total pts
compute_pts_allowed(all_logs)  # → {team_id: mean opp pts}
```

**DVP (defense-vs-position)** — computed from the current season game logs by filtering rows where the opponent abbreviation matches the parsed `matchup` field:
```
"PHI vs. ORL"  →  opponent = ORL  (home game for PHI)
"PHI @ ORL"    →  opponent = ORL  (away game for PHI)
```

**Lineup features** — `n_teammates_absent`, `star_absent`, `pg_absent`, `team_pts_pg_available` are derived by comparing the team's season roster (everyone who appeared in at least one game log) against today's active roster from `commonteamroster`.

### 19.6 Running the CLI

```bash
# From the project root using the .venv
.venv/bin/python -m today.cli
```

On first run for a day, loading takes 30–90 seconds (5 API calls). After selecting a game, roster fetching adds ~5 seconds. All season-level data is fetched once and reused across game selections.

Optional `.env` entry:
```
THE_ODDS_API_KEY=your_key_here
```

Get a free key at [the-odds-api.com](https://the-odds-api.com) (email signup, no credit card, 500 requests/month — enough for the whole playoff run).

---

## 20. Feature Reference

The full list of features used by all three stat models. These 43 columns make up `COMMON_FEATURES` in [features/assemble.py](features/assemble.py) and are produced identically by both the training pipeline and the live `today/` module.

Two features were removed after zero-importance analysis: `is_back_to_back` (fully redundant with `days_rest`) and `is_first_season` (fully redundant with `prior_*` columns). Both had 0 split importance across all three models in every training run.

The **minutes model** (`models/train_minutes.py`) uses a separate 27-feature set defined by `MINUTES_FEATURES`. These overlap with `COMMON_FEATURES` but add series-scoped recency features and `player_id` as a native categorical. See section 9.3 for details.

### Rolling player performance

These are computed from the player's game logs **prior to the game being predicted** (no same-game leakage). All use `.shift(1)` in the training pipeline and a `game_date < today` filter in the live module.

| Feature | Description |
|---|---|
| `roll5_pts` | Mean points over last 5 games |
| `roll10_pts` | Mean points over last 10 games |
| `roll20_pts` | Mean points over last 20 games |
| `season_avg_pts` | Season-to-date points average |
| `roll5_reb` | Mean rebounds over last 5 games |
| `roll10_reb` | Mean rebounds over last 10 games |
| `roll20_reb` | Mean rebounds over last 20 games |
| `season_avg_reb` | Season-to-date rebounds average |
| `roll5_ast` | Mean assists over last 5 games |
| `roll10_ast` | Mean assists over last 10 games |
| `roll20_ast` | Mean assists over last 20 games |
| `season_avg_ast` | Season-to-date assists average |
| `roll5_min` | Mean minutes over last 5 games |
| `roll10_min` | Mean minutes over last 10 games |
| `roll20_min` | Mean minutes over last 20 games |
| `season_avg_min` | Season-to-date minutes average |
| `roll5_std_pts` | Std dev of points over last 5 games (short-term volatility) |
| `roll5_std_reb` | Std dev of rebounds over last 5 games |
| `roll5_std_ast` | Std dev of assists over last 5 games |
| `roll5_std_min` | Std dev of minutes over last 5 games |

**Why multiple windows?** The 5-game window captures recent form and injuries coming back; the 20-game window captures a player's stable baseline. The model learns to weight them dynamically.

### Defense vs. position (DVP)

How much the opposing team has allowed to players of the same position group (Guard / Forward / Center) this season.

| Feature | Description |
|---|---|
| `dvp_pts` | Mean points scored against opponent by players of the same position group this season |
| `dvp_reb` | Mean rebounds scored against opponent by players of the same position group |
| `dvp_ast` | Mean assists scored against opponent by players of the same position group |
| `dvp_n_games` | Number of games in the DVP sample (sample size indicator) |

**Why it matters:** A team may have a weak perimeter defense but elite frontcourt defense. Raw defensive rating misses this split. DVP gives the model a position-specific matchup quality signal.

### Opponent team context

Season-level stats for the opposing team.

| Feature | Description |
|---|---|
| `opp_pace` | Opponent's pace (possessions per 48 min) — higher pace = more stat opportunities |
| `opp_def_rating` | Opponent's defensive rating (points allowed per 100 possessions) |
| `opp_pts_allowed_pg` | Opponent's average points allowed per game |

### Scheduling and rest

| Feature | Description |
|---|---|
| `days_rest` | Days since the player's last game, capped at 7 (7 = long rest or season opener) |
| `is_home` | 1 if the player's team is the home team |
| `games_played_this_season` | Number of games played before this one (0 at season start) |
| `days_into_season` | Days elapsed since the first game of the season |
| `games_in_last_7_days` | Number of games the player played in the prior 7 days |
| `is_playoffs` | 1 if the game is a playoff or play-in game (derived from NBA game_id prefix: `4xxxxxxx` = playoffs, `5xxxxxxx` = play-in) |

**Why rest matters:** Cumulative fatigue captured by `days_rest` and `games_in_last_7_days`. `is_back_to_back` was removed — zero importance in all models, fully redundant with `days_rest = 1`.

### Lineup and teammate context

Who is missing from a player's team affects both their usage and opportunity.

| Feature | Description |
|---|---|
| `n_teammates_absent` | Number of teammates missing from the game relative to the season roster |
| `star_absent` | 1 if the team's highest-scoring player is absent |
| `pg_absent` | 1 if the team's primary ball-handler (highest-assist guard) is absent |
| `team_pts_pg_available` | Sum of season PPG for all available teammates (captures the total scoring load on the floor) |

**Why this matters:** When a star is out, role players often see large usage spikes. `team_pts_pg_available` quantifies how much scoring firepower is actually available, not just who is missing.

### Prior-season advanced metrics

Efficiency metrics from the **previous** NBA season. These provide a stable baseline for new-season predictions where current-season samples are small, and they carry information about a player's role and efficiency that early rolling stats miss.

| Feature | Description |
|---|---|
| `prior_usg_pct` | Prior-season usage rate — share of team plays used while on the floor |
| `prior_ts_pct` | Prior-season true shooting % — overall scoring efficiency |
| `prior_ast_pct` | Prior-season assist % — share of teammate field goals assisted |
| `prior_reb_pct` | Prior-season rebound % — share of available rebounds grabbed |
| `prior_min_per_game` | Prior-season minutes per game |

Missing values are imputed by position-group median, then global median. `is_first_season` was removed — zero importance in all models, fully redundant with the `prior_*` columns being imputed.

**In the training pipeline:** prior stats are joined from `advanced_stats` table using the prior season label.

**In the live module:** prior stats are fetched from `LeagueDashPlayerStats` for the prior season string (e.g. `2024-25` for a `2025-26` game).

### Predicted minutes

| Feature | Description |
|---|---|
| `pred_min` | Pre-game prediction of minutes played. **During training:** set to actual minutes so stat models learn the true minutes→production relationship without compounding prediction noise. **At inference:** produced by the `HurdleMinutesModel` (`models/results/minutes/lightgbm.pkl`) — P(play) × E[min \| play]. DFF projected minutes override the model when available. |

**Why it matters:** Expected minutes is the strongest upstream driver of all three stat targets. When a key player is absent and a bench player's expected minutes jump from 15 to 32, `pred_min` propagates that load shift directly into the stat predictions, rather than relying on the model to infer it from lineup flags alone.

### Minutes model — additional features

These features are used by the minutes hurdle model only (not the stat models). They are computed by `features/series.py` and `today/features.py`.

| Feature | Description |
|---|---|
| `prev_game_min_same_series` | Player's minutes in the previous game of this specific playoff series |
| `avg_min_in_current_series` | Running mean of the player's minutes so far in this series |
| `min_last_playoff_game` | Most recent prior playoff game's minutes for this player (any series) |
| `series_lead` | Team wins minus losses entering this game (+3 to −3) |
| `is_elimination_game` | 1 if either side has 3 wins entering the game |
| `prev_game_margin` | Team pts minus opp pts in the previous game of this series |
| `player_id` | Player identity as a native LightGBM categorical — allows the model to learn per-player minute baselines directly |

---

## 21. Summary

This codebase is a modular NBA stat-forecasting pipeline with:

- robust free-data ingestion and schema normalization,
- deterministic feature engineering from local historical data,
- LightGBM training with reproducible splits and early stopping,
- a gambling evaluation layer that validates model edge against real sportsbook lines,
- a live prediction CLI that fetches today's games and applies trained models in real time.

The most critical modules for understanding behavior are:

- [collection/free_data.py](collection/free_data.py)
- [features/assemble.py](features/assemble.py)
- [features/series.py](features/series.py) — playoff series feature engineering
- [models/train.py](models/train.py)
- [models/train_minutes.py](models/train_minutes.py) — hurdle minutes model
- [models/gambling_eval.py](models/gambling_eval.py)
- [today/fetch.py](today/fetch.py)
- [today/features.py](today/features.py)
