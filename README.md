# NBA Player Prop Prediction System

A machine learning pipeline that predicts NBA player **points**, **rebounds**, and **assists** from free public data, with a live CLI for same-day predictions and optional sportsbook edge analysis.

**No paid data subscriptions required.** The training pipeline runs on historical CSVs from public sources; live predictions pull from free NBA stats endpoints.

---

## Technical Highlights

- **Zero-leakage feature engineering** — rolling statistics use `.shift(1)` to exclude the current game; train/val/test split is strictly chronological so the model never sees future data during training
- **Playoff series features from game_id structure** — series lead, elimination game status, and prior-game margin are decoded directly from the NBA's `game_id` encoding (`4SSRRMMG` format), requiring no external data source
- **Hurdle minutes model** — playing time is zero-inflated in the playoffs; the model correctly handles this with a two-stage architecture: `P(play) × E[minutes | plays]`
- **Quantile regression at α = 0.55** — predicts the 55th-percentile outcome rather than the mean, counteracting consistent underprediction of high-usage players caused by regression to the mean
- **Isotonic calibration with ECE reporting** — post-hoc probability calibration is fitted on the validation set; Expected Calibration Error is checked against thresholds at the end of each training run
- **Training / inference parity** — the same 43 features are built identically in the offline pipeline and the live CLI; no silent feature drift
- **Gambling P&L validation** — model predictions are joined with real historical sportsbook lines (BettingPros 2021-22 data) and simulated as 1-unit bets to confirm edge beyond just MAE metrics

---

## Architecture

```
TRAINING PIPELINE  (python pipeline.py)
─────────────────────────────────────────────────────────────────────
 Free CSVs / archive                                    Models
  PlayerStatistics   ─▶  SQLite DB  ─▶  43-feature  ─▶  ─────────────
  Games                   ─────────     dataset        Minutes hurdle
  etc.                    raw_game_logs                  P(play) ×
                          advanced_stats  Features:      E[min|play]
                          team_stats      · rolling avg
                          player_pos      · DVP         Points / Reb /
                                          · opponent    Ast models
                                          · lineup      Quantile α=0.55
                                          · schedule    Two-layer
                                          · series      ensemble
                                          · prior stats
                                               │
                                        Isotonic calibration
                                        (ECE reported per prop)

LIVE INFERENCE  (python -m today.cli)
─────────────────────────────────────────────────────────────────────
 stats.nba.com  ─▶  Feature  ─▶  Quantile predictions  ─▶  CLI table
  schedule           parity       + calibrated probs        (optional:
  game logs          (same 43     + Kelly sizing             DraftKings
  rosters            features)                               odds + EV)
  team stats
```

---

## Project Structure

```
NBA_Prediction_Model/
│
├── pipeline.py                    # Full training pipeline entry point
├── config.py                      # Central config — paths, seasons, model params
├── requirements.txt
│
├── collection/                    # Data ingestion and storage
│   ├── free_data.py               #   Schema-flexible CSV ingestion + archive extraction
│   ├── collect_game_logs.py       #   Load player-game logs into SQLite
│   ├── collect_advanced_stats.py  #   Derive USG%, TS%, AST% per player-season
│   ├── collect_team_stats.py      #   Team pace, ratings, defensive context
│   ├── collect_injuries.py        #   Absence proxies from roster comparison (optional)
│   ├── collect_odds.py            #   Historical sportsbook lines (optional)
│   └── utils.py                   #   Name normalisation, fuzzy matching, batch upsert
│
├── db/
│   └── schema.py                  # SQLite table definitions and indexes
│
├── features/                      # Feature engineering (training pipeline)
│   ├── assemble.py                #   Master dataset builder + chronological splits
│   ├── rolling.py                 #   Rolling window stats (zero-leakage via shift(1))
│   ├── matchup.py                 #   Opponent context + Defence-vs-Position (DVP)
│   ├── lineup.py                  #   Teammate availability features
│   ├── context.py                 #   Rest days, schedule, playoff flags from game_id
│   └── series.py                  #   Playoff series state decoded from game_id structure
│
├── models/                        # Model training and evaluation
│   ├── train.py                   #   Quantile regression + two-layer ensemble
│   ├── train_minutes.py           #   Hurdle minutes model
│   ├── evaluate.py                #   MAE, over-rate, star vs. role breakdown
│   ├── calibrate.py               #   Isotonic calibration + ECE reporting
│   └── gambling_eval.py           #   P&L backtest on 2021-22 holdout season
│
├── today/                         # Live prediction CLI
│   ├── cli.py                     #   Main entry point — orchestrates full live flow
│   ├── fetch.py                   #   stats.nba.com data fetching (schedule, logs, rosters)
│   ├── features.py                #   Feature replication for today's games
│   ├── predict.py                 #   Model loading + quantile prediction interface
│   ├── odds.py                    #   The-Odds-API integration (optional)
│   ├── ev.py                      #   EV and Kelly sizing — pure math, fully tested
│   ├── dff.py                     #   Projected minutes from CSV or season average
│   └── budget.py                  #   API credit tracking
│
└── tests/
    └── test_ev.py                 # Unit tests — EV, Kelly, implied probability, vig removal
```

---

## Quick Start

**Requirements:** Python 3.11+

> macOS users: LightGBM requires OpenMP — `brew install libomp`

```bash
git clone https://github.com/franciscomrato/NBA_Prediction_Model.git
cd NBA_Prediction_Model
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env to set your data paths
```

---

## Training Pipeline

The pipeline requires no internet access for training — it works entirely from historical CSVs that you provide (e.g., the [NBA Games dataset](https://www.kaggle.com/datasets/nathanlauga/nba-games) on Kaggle). Drop the downloaded archive in `~/Downloads/` and the pipeline auto-extracts it.

```bash
# Full run: collection → feature engineering → training → calibration
python pipeline.py

# Skip collection if the SQLite database is already populated
python pipeline.py --skip-collection

# Optional tables: injury proxies and historical odds
python pipeline.py --derive-injury-proxies --collect-odds
```

**Outputs written to `data/` and `models/results/`:**

| File | Description |
|---|---|
| `data/nba_props.db` | SQLite database with all collected tables |
| `data/master_dataset.parquet` | 43-feature training dataset (all props combined) |
| `data/points_dataset.parquet` | Per-prop dataset for points |
| `data/rebounds_dataset.parquet` | Per-prop dataset for rebounds |
| `data/assists_dataset.parquet` | Per-prop dataset for assists |
| `models/results/minutes/lightgbm.pkl` | Hurdle minutes model |
| `models/results/{prop}/lightgbm.pkl` | Stat model for each prop |
| `models/results/{prop}/calibration.pkl` | Isotonic calibration map |
| `models/results/benchmark_results.csv` | MAE / over-rate / star vs. role comparison |

---

## Live Predictions

After training, run predictions for tonight's games:

```bash
.venv/bin/python -m today.cli
```

The CLI fetches the schedule, game logs, and rosters from `stats.nba.com` (free, no account required), builds all 43 features in real time, and displays a prediction table:

```
══════════════════════════════════════════════════════════════════
  Orlando Magic  @  Philadelphia 76ers   [7:00 pm ET]
══════════════════════════════════════════════════════════════════
                           ── PTS ──           ── REB ──           ── AST ──
Player                  Tm   Pred  Line  Edge   Pred  Line  Edge   Pred  Line  Edge
────────────────────────────────────────────────────────────────────────────────────
Tyrese Maxey           PHI   19.1  19.5  -0.4    3.2   3.0  +0.2    4.8   4.5  +0.3
Joel Embiid            PHI   23.2  24.5  -1.3    6.1   6.5  -0.4    3.3   3.5  -0.2
```

`Edge` = model prediction minus sportsbook line. Positive means the model predicts the player goes **over**.

**With a free [The-Odds-API](https://the-odds-api.com) key** (500 requests/month, email signup only), the CLI additionally fetches live DraftKings / FanDuel / BetMGM prop lines, ranks opportunities by expected value, sizes bets with the Kelly criterion, and supports interactive alt-line deep-dives.

```bash
.venv/bin/python -m today.cli \
  --min-edge 0.04 \
  --max-bets 10 \
  --stat points \
  --bankroll 1000 \
  --kelly-fraction 0.25
```

Add your key to `.env`:

```
THE_ODDS_API_KEY=your_key_here
```

Without it the CLI still runs — predictions display and prop lines show as `---`.

---

## Feature Engineering

43 features across six categories, all constructed with strict temporal ordering:

| Category | Features | Key Design Note |
|---|---|---|
| **Rolling form** | 5 / 10 / 20-game rolling avg and std for pts, reb, ast, min; per-minute rates | `.shift(1)` on every window — the current game is never included |
| **Opponent context** | Pace, defensive rating, pts allowed per game | Prior-season fallback when fewer than 5 current-season games |
| **Defence vs. Position (DVP)** | Points, rebounds, assists allowed to each position group | Cumulative sum minus the current game — zero leakage within season |
| **Lineup** | Teammates absent, star absent, PG absent, available team scoring | Seasonal roster vs. game-day roster comparison |
| **Schedule / context** | Rest days, home/away, days into season, games in last 7, playoff flag | Playoff flag read from `game_id[0]` prefix — more reliable than calendar heuristics |
| **Playoff series state** | Series lead, elimination game flag, prior-game margin, series-scoped minutes | Fully decoded from `game_id` in format `4SSRRMMG` — no external dependency |
| **Prior-season profile** | USG%, TS%, AST%, REB%, minutes per game | Position-group median → global median imputation for first-season players |

---

## Model Architecture

### Stat Models — points, rebounds, assists

Each prop is trained as a two-layer ensemble:

- **Layer 1 (mean):** LightGBM with RMSE loss, learning `E[y | X]`
- **Layer 2 (volatility):** LightGBM with MAE loss on `|residuals|`, learning conditional scale
- **Combination:** Log-normal CDF with per-usage-tier skewness adjustment (role / mid / star tiers)
- **Quantile model:** CatBoost quantile regression at **α = 0.55**
- **Calibration:** Isotonic regression on the validation set; ECE < 0.02 required

**Why α = 0.55 and not 0.50?**
Star players (≥ 22 PPG) have higher real-world production variance than a mean model predicts — the symmetric Gaussian consistently under-predicts their upside. Shifting to the 55th-percentile target corrects this bias where it matters most. For role players (< 12 PPG) the effect is negligible.

### Minutes Model — hurdle architecture

NBA playing time is zero-inflated: bench players can log DNP-CDs while starters' minutes spike in playoff elimination games. A single regression over this distribution produces biased estimates. The hurdle model solves this with two independent stages:

1. **Play classifier** — `P(minutes ≥ 5)` trained as a binary LightGBM classifier
2. **Conditional regressor** — `E[log(minutes) | played]` trained on players who appeared
3. **Expected minutes** — `P(play) × exp(E[log min | play])`, clipped to [0, 48]

Series-specific features (`prev_game_min_same_series`, `avg_min_in_current_series`, `is_elimination_game`) are the primary signals driving playoff adjustments.

---

## Validation

### Standard evaluation

- **Split:** Chronological — oldest 70% train, next 20% validation, newest 10% test. No future game data is ever visible during training.
- **Metrics:** MAE, RMSE, over-rate (target ≈ 45% for α = 0.55), star MAE (games ≥ 25 pts), role MAE
- Results are written to `models/results/benchmark_results.csv` after each run.

### Gambling P&L evaluation (2021-22 holdout)

`models/gambling_eval.py` provides a second, fully independent validation pass:

- Re-trains on all seasons **except** 2021-22
- Predicts points for all 2021-22 games
- Joins predictions with historical BettingPros prop lines
- Simulates 1-unit bets at edge thresholds of 0, 1, 2, and 3 points
- Reports net P&L, win rate, and ROI per model and threshold

A model with strong MAE still needs to be tested against real lines. This evaluation confirms the predictions carry actionable edge and aren't just low-error fits to the training distribution.

> Break-even win rate at −115 juice: **~53.5%**

---

## Configuration

Copy `.env.example` to `.env` and configure as needed:

| Variable | Default | Description |
|---|---|---|
| `FREE_DATA_ARCHIVE_PATH` | `~/Downloads/archive.zip` | Path to your historical CSV archive |
| `FREE_DATA_DIR` | `data/external/` | Directory for extracted CSVs |
| `SEASONS` | *(all seasons since 2018)* | Comma-separated override, e.g. `2021-22,2022-23,2023-24` |
| `FIRST_SEASON_START_YEAR` | `2018` | Earliest season when `SEASONS` is not set |
| `THE_ODDS_API_KEY` | *(none)* | Optional — enables live prop lines in the CLI |

---

## Running Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

The test suite covers the EV and Kelly math end-to-end — American odds conversion, implied probability, two-sided and one-sided vig removal, expected value, Kelly fraction, round-trip calibration, and `QuantilePrediction` monotonicity enforcement.

---

## Tech Stack

| Layer | Library / Version |
|---|---|
| Data storage | SQLite (Python built-in `sqlite3`) |
| Data processing | pandas 2.2, NumPy 1.26 |
| Model training | LightGBM 4.3, CatBoost ≥ 1.2, XGBoost 2.0 |
| Calibration | scikit-learn 1.4 (`IsotonicRegression`) |
| Serialisation | pyarrow / Parquet |
| NBA data (live) | nba_api 1.4, requests 2.31 |
| Testing | pytest |
| Python | 3.11+ |
