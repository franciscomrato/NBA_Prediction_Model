"""Load, merge, and persist feature datasets for model training."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import (
    DB_PATH,
    MIN_GAMES_FOR_ROW,
    MIN_MINUTES,
    PROPS,
    SEASONS,
    SPLIT_RANDOM_SEED,
    SPLIT_TEST_RATIO,
    SPLIT_TRAIN_RATIO,
    SPLIT_VAL_RATIO,
    ensure_directories,
)
from features.context import compute_rest_features
from features.lineup import compute_lineup_features
from features.matchup import compute_dvp, compute_matchup_features
from features.rolling import compute_rolling_features


COMMON_FEATURES = [
    "roll5_pts",
    "roll10_pts",
    "roll20_pts",
    "season_avg_pts",
    "roll5_reb",
    "roll10_reb",
    "roll20_reb",
    "season_avg_reb",
    "roll5_ast",
    "roll10_ast",
    "roll20_ast",
    "season_avg_ast",
    "roll5_min",
    "roll10_min",
    "roll20_min",
    "season_avg_min",
    "roll5_std_pts",
    "roll5_std_reb",
    "roll5_std_ast",
    "roll5_std_min",
    "dvp_pts",
    "dvp_reb",
    "dvp_ast",
    "dvp_n_games",
    "opp_pace",
    "opp_def_rating",
    "opp_pts_allowed_pg",
    "days_rest",
    "is_home",
    "games_played_this_season",
    "days_into_season",
    "n_teammates_absent",
    "star_absent",
    "pg_absent",
    "team_pts_pg_available",
    "prior_usg_pct",
    "prior_ts_pct",
    "prior_ast_pct",
    "prior_reb_pct",
    "prior_min_per_game",
    "games_in_last_7_days",
    "is_playoffs",
    "pred_min",
    "roll5_pts_per_min",
    "roll5_reb_per_min",
    "roll5_ast_per_min",
]

TARGET_MAP = {"points": "pts", "rebounds": "reb", "assists": "ast"}
TARGET_SUFFIX = {"points": "pts", "rebounds": "reb", "assists": "ast"}


def _season_to_prior(season: str) -> str | None:
    try:
        start, _ = season.split("-")
        prior_start = int(start) - 1
        prior_end = int(start[-2:])
        return f"{prior_start}-{prior_end:02d}"
    except Exception:  # noqa: BLE001
        return None


def join_prior_season_stats(df: pd.DataFrame, advanced_stats: pd.DataFrame) -> pd.DataFrame:
    """Attach prior-season advanced metrics and impute first-season gaps."""
    out = df.copy()
    out["prior_season"] = out["season"].map(_season_to_prior)

    prior = advanced_stats[
        ["player_id", "season", "usg_pct", "ts_pct", "ast_pct", "reb_pct", "min_per_game"]
    ].rename(
        columns={
            "season": "prior_season",
            "usg_pct": "prior_usg_pct",
            "ts_pct": "prior_ts_pct",
            "ast_pct": "prior_ast_pct",
            "reb_pct": "prior_reb_pct",
            "min_per_game": "prior_min_per_game",
        }
    )
    out = out.merge(prior, on=["player_id", "prior_season"], how="left")

    prior_cols = [
        "prior_usg_pct",
        "prior_ts_pct",
        "prior_ast_pct",
        "prior_reb_pct",
        "prior_min_per_game",
    ]
    out["is_first_season"] = out[prior_cols].isna().all(axis=1).astype(int)

    # Position-aware median imputation; fallback to global median.
    for col in prior_cols:
        if "position_group" in out.columns:
            out[col] = out[col].fillna(out.groupby("position_group")[col].transform("median"))
        out[col] = out[col].fillna(out[col].median())

    return out


def add_predicted_minutes(master_df: pd.DataFrame) -> pd.DataFrame:
    """Set pred_min to the actual minutes played for training purposes.

    During training we use the ground-truth minutes so the stat models learn
    the true relationship between playing time and production.  At inference
    time, the today/ pipeline substitutes externally-sourced projected minutes
    (e.g., Daily Fantasy Fuel) into the same feature slot.

    This replaces the former minutes sub-model approach, which injected
    prediction noise into the stat models' training data.
    """
    out = master_df.copy()
    out["pred_min"] = out["min"]
    return out


def _load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    conn = sqlite3.connect(DB_PATH)
    # SEASONS is ordered oldest→newest; filter to the configured window.
    first_season = SEASONS[0] if SEASONS else None
    season_clause = "AND season >= ?" if first_season else ""
    params: list = [MIN_MINUTES]
    if first_season:
        params.append(first_season)
    game_logs = pd.read_sql_query(
        f"""
        SELECT *
        FROM raw_game_logs
        WHERE min >= ?
        {season_clause}
        ORDER BY player_id, game_date ASC
        """,
        conn,
        params=params,
    )
    advanced_stats = pd.read_sql_query("SELECT * FROM advanced_stats", conn)
    team_stats = pd.read_sql_query("SELECT * FROM team_stats", conn)
    positions = pd.read_sql_query("SELECT * FROM player_positions", conn)
    conn.close()
    return game_logs, advanced_stats, team_stats, positions


def _apply_master_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out[out["games_played_this_season"] >= MIN_GAMES_FOR_ROW]
    out = out[out["position_group"].notna()]
    return out.reset_index(drop=True)


def assemble_dataset() -> pd.DataFrame:
    """Assemble one master row-per-player-game dataset with all features."""
    ensure_directories()
    (
        game_logs,
        advanced_stats,
        team_stats,
        positions,
    ) = _load_tables()

    if game_logs.empty:
        raise ValueError("No game logs found. Run collection scripts first.")

    df = compute_rolling_features(game_logs)
    df = compute_rest_features(df)
    df = compute_lineup_features(df, advanced_stats, positions)
    df = compute_matchup_features(df, team_stats, positions, game_totals=None)

    dvp = compute_dvp(df, positions)
    df = df.merge(dvp, on=["game_id", "player_id"], how="left")

    df = join_prior_season_stats(df, advanced_stats)
    df = _apply_master_filters(df)

    Path("data").mkdir(exist_ok=True)
    df.to_parquet("data/master_dataset.parquet", index=False)
    return df


def create_prop_datasets(master_df: pd.DataFrame) -> dict[str, dict[str, pd.DataFrame | pd.Series]]:
    """Build per-prop datasets and save them to Parquet files."""
    datasets: dict[str, dict[str, pd.DataFrame | pd.Series]] = {}

    for prop in PROPS:
        target_col = TARGET_MAP[prop]
        prop_features = COMMON_FEATURES

        required = [target_col] + prop_features
        subset = master_df.dropna(subset=[c for c in required if c in master_df.columns]).copy()
        subset = subset.sort_values("game_date").reset_index(drop=True)

        X = subset[prop_features].copy()
        y = subset[target_col].copy()
        meta = subset[
            [
                "game_id",
                "player_id",
                "player_name",
                "game_date",
                "season",
            ]
        ].copy()

        full = pd.concat(
            [
                meta.reset_index(drop=True),
                X.reset_index(drop=True),
                y.reset_index(drop=True).rename(f"target_{TARGET_SUFFIX[prop]}"),
            ],
            axis=1,
        )
        full.to_parquet(f"data/{prop}_dataset.parquet", index=False)

        datasets[prop] = {
            "X": X,
            "y": y,
            "meta": meta,
            "feature_columns": X.columns.tolist(),
        }
        print(f"{prop}: {len(full)} rows, {len(X.columns)} features")

    return datasets


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
) -> dict[str, tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """Chronological split: oldest 70% → train, next 20% → val, newest 10% → test.

    Rows are ordered by game_date so the model is always trained on historical
    data and evaluated on the most recent games. This prevents temporal leakage
    where future game data would otherwise bleed into the training set.
    """
    ratio_sum = SPLIT_TRAIN_RATIO + SPLIT_VAL_RATIO + SPLIT_TEST_RATIO
    if abs(ratio_sum - 1.0) > 1e-9:
        raise ValueError(
            "Split ratios must sum to 1.0. "
            f"Got train={SPLIT_TRAIN_RATIO}, val={SPLIT_VAL_RATIO}, test={SPLIT_TEST_RATIO}."
        )

    sorted_idx = meta.sort_values("game_date").index.to_numpy()
    n = len(sorted_idx)

    train_end = int(n * SPLIT_TRAIN_RATIO)
    val_end = train_end + int(n * SPLIT_VAL_RATIO)

    train_idx = sorted_idx[:train_end]
    val_idx = sorted_idx[train_end:val_end]
    test_idx = sorted_idx[val_end:]

    return {
        "train": (X.loc[train_idx], y.loc[train_idx], meta.loc[train_idx]),
        "val": (X.loc[val_idx], y.loc[val_idx], meta.loc[val_idx]),
        "test": (X.loc[test_idx], y.loc[test_idx], meta.loc[test_idx]),
    }


def split_dataset_holdout_season(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    holdout_season: str = "2021-22",
    val_ratio: float = 0.20,
) -> dict[str, tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """Hold one full season out as the test set; randomly split the rest into train/val.

    No data from *holdout_season* appears in training or validation, making this
    a clean temporal evaluation: train on the past, predict on the holdout year.
    """
    test_mask = meta["season"] == holdout_season
    if not test_mask.any():
        raise ValueError(
            f"Season '{holdout_season}' not found in dataset. "
            f"Available seasons: {sorted(meta['season'].unique())}"
        )

    test_idx = meta.index[test_mask]
    train_val_idx = meta.index[~test_mask]

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio,
        shuffle=True,
        random_state=SPLIT_RANDOM_SEED,
    )

    return {
        "train": (X.loc[train_idx], y.loc[train_idx], meta.loc[train_idx]),
        "val": (X.loc[val_idx], y.loc[val_idx], meta.loc[val_idx]),
        "test": (X.loc[test_idx], y.loc[test_idx], meta.loc[test_idx]),
    }
