"""Train a minutes-played prediction model.

Architecture
------------
A two-part ("hurdle") model, plus quantile heads for uncertainty:

  1. Play classifier      P(min >= PLAY_THRESHOLD)   — LightGBM binary
  2. Conditional regressor E[log min | min >= thr]   — LightGBM regression
  3. Quantile heads        Q20 / Q50 / Q80 of log(min | played)

Expected minutes = P(play) * exp(reg).  Quantile predictions on the original
scale are exp(quantile of log(min)); only the played branch.

Why this shape
  - Minutes are zero-inflated: deep bench gets DNP-CDs, stars always play.
    A single regressor on log(min) can't represent the 0 spike.
  - In the playoffs, both shifts happen simultaneously — rotations shrink
    (more bench DNPs) AND starters' minutes jump — so modelling P(play) and
    minutes-given-play separately matches the data-generating process.
  - Quantile heads give interval width for bet sizing.

Features
--------
Only causal drivers of minutes (no pts/reb/ast outcomes).  Notable additions
vs. the prior model:

  * Series-scoped recency (prev_game_min_same_series, avg_min_in_current_series,
    min_last_playoff_game) — the single strongest playoff signal.
  * Series context (series_lead, is_elimination_game, prev_game_margin).
  * player_id as a LightGBM categorical — lets the model learn per-player
    baselines natively instead of leaning on the averaged prior_min_per_game.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import (
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import DB_PATH, MODELS_DIR, SEASONS, ensure_directories
from features.assemble import join_prior_season_stats, split_dataset
from features.context import compute_rest_features
from features.lineup import compute_lineup_features
from features.matchup import compute_dvp, compute_matchup_features
from features.rolling import compute_rolling_features
from features.series import compute_series_features


PLAY_THRESHOLD = 5.0  # minutes; below this we treat the game as a DNP-CD

MINUTES_FEATURES = [
    # Player identity — LGBM categorical
    "player_id",
    # Player's own recent minutes history
    "roll5_min", "roll10_min", "roll20_min", "season_avg_min", "roll5_std_min",
    # Series-scoped recency (playoff-critical)
    "prev_game_min_same_series", "avg_min_in_current_series",
    "min_last_playoff_game",
    # Schedule and fatigue context
    "days_rest", "games_in_last_7_days",
    # Season positioning
    "games_played_this_season", "days_into_season", "is_playoffs",
    # Playoff / series context
    "playoff_round", "series_game_number",
    "series_lead", "is_elimination_game", "prev_game_margin",
    # Lineup context
    "n_teammates_absent", "star_absent", "pg_absent", "team_pts_pg_available",
    # Prior-season baseline
    "prior_min_per_game", "prior_usg_pct",
    # Opponent pace
    "opp_pace",
    # Player profile
    "is_first_season",
]

CATEGORICAL_FEATURES = ["player_id"]

_REG_PARAMS = dict(
    n_estimators=600, learning_rate=0.05, max_depth=6, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    min_data_in_leaf=30, n_jobs=-1, random_state=42,
    early_stopping_rounds=50, verbose=-1,
)

_CLF_PARAMS = dict(
    n_estimators=500, learning_rate=0.05, max_depth=6, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0,
    min_data_in_leaf=30, n_jobs=-1, random_state=42,
    early_stopping_rounds=50, verbose=-1,
)


class HurdleMinutesModel:
    """P(play) * exp(log-min | play), with optional quantile heads."""

    def __init__(
        self,
        classifier: LGBMClassifier,
        regressor: LGBMRegressor,
        feature_cols: list[str],
        categorical_cols: list[str],
        quantile_regressors: dict[float, LGBMRegressor] | None = None,
        play_threshold: float = PLAY_THRESHOLD,
    ) -> None:
        self.classifier = classifier
        self.regressor = regressor
        self.feature_cols = list(feature_cols)
        self.categorical_cols = list(categorical_cols)
        self.quantile_regressors = quantile_regressors or {}
        self.play_threshold = play_threshold

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.reindex(columns=self.feature_cols).copy()
        for c in self.categorical_cols:
            if c in X.columns:
                X[c] = X[c].astype("category")
        return X

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_p = self._prep(X)
        p_play = self.classifier.predict_proba(X_p)[:, 1]
        mu_log = self.regressor.predict(X_p)
        cond_min = np.exp(mu_log).clip(0, 48)
        return (p_play * cond_min).clip(0, 48)

    def predict_p_play(self, X: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self._prep(X))[:, 1]

    def predict_min_given_play(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.regressor.predict(self._prep(X))).clip(0, 48)

    def predict_quantile(self, X: pd.DataFrame, q: float) -> np.ndarray:
        if q not in self.quantile_regressors:
            raise KeyError(f"No quantile head trained for q={q}. "
                           f"Available: {sorted(self.quantile_regressors)}")
        return np.exp(self.quantile_regressors[q].predict(self._prep(X))).clip(0, 48)


def build_minutes_dataset(playoffs_only: bool = False) -> pd.DataFrame:
    """Assemble training data with no minimum-minutes filter (min >= 1).

    Passes through all feature builders including the new series module.
    """
    ensure_directories()
    conn = sqlite3.connect(DB_PATH)
    first_season = SEASONS[0] if SEASONS else None
    season_clause = "AND season >= ?" if first_season else ""
    params: list = [first_season] if first_season else []
    game_logs = pd.read_sql_query(
        f"""
        SELECT *
        FROM raw_game_logs
        WHERE min >= 1
        {season_clause}
        ORDER BY player_id, game_date ASC
        """,
        conn, params=params,
    )
    advanced_stats = pd.read_sql_query("SELECT * FROM advanced_stats", conn)
    team_stats = pd.read_sql_query("SELECT * FROM team_stats", conn)
    positions = pd.read_sql_query("SELECT * FROM player_positions", conn)
    conn.close()

    if game_logs.empty:
        raise ValueError("No game logs found. Run collection scripts first.")

    df = compute_rolling_features(game_logs)
    df = compute_rest_features(df)
    df = compute_lineup_features(df, advanced_stats, positions)
    df = compute_matchup_features(df, team_stats, positions, game_totals=None)
    dvp = compute_dvp(df, positions)
    df = df.merge(dvp, on=["game_id", "player_id"], how="left")
    df = join_prior_season_stats(df, advanced_stats)
    df = compute_series_features(df)
    df = df[df["position_group"].notna()].reset_index(drop=True)

    if playoffs_only:
        pre = len(df)
        mask = df["game_id"].astype(str).str[0].isin(["4", "5"])
        df = df[mask].reset_index(drop=True)
        print(f"  Playoffs-only filter: {pre:,} → {len(df):,} rows")

    print(f"  Minutes dataset: {len(df):,} rows")
    return df


def _make_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df[MINUTES_FEATURES].copy()
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype("category")
    return X


def _sample_weight(is_playoffs: pd.Series) -> pd.Series | None:
    is_po = is_playoffs.fillna(0).astype(bool)
    n_po, n_rs = int(is_po.sum()), int((~is_po).sum())
    if n_po == 0 or n_rs == 0:
        return None
    w = n_rs / n_po
    return pd.Series(np.where(is_po, w, 1.0), index=is_playoffs.index)


def train_minutes_model(df: pd.DataFrame | None = None) -> HurdleMinutesModel:
    """Train, evaluate, and save the hurdle + quantile minutes model."""
    if df is None:
        df = build_minutes_dataset()

    subset = df.dropna(subset=["min"]).sort_values("game_date").reset_index(drop=True)
    X = _make_X(subset)
    y = subset["min"].astype(float).copy()
    meta = subset[["game_id", "player_id", "player_name", "game_date", "season"]].copy()

    splits = split_dataset(X, y, meta)
    X_train, y_train, _ = splits["train"]
    X_val,   y_val,   _ = splits["val"]
    X_test,  y_test,  _ = splits["test"]
    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    w_train = _sample_weight(X_train["is_playoffs"])
    w_val   = _sample_weight(X_val["is_playoffs"])

    # ---------- 1. Play classifier: P(min >= PLAY_THRESHOLD) ----------
    y_train_play = (y_train >= PLAY_THRESHOLD).astype(int)
    y_val_play   = (y_val   >= PLAY_THRESHOLD).astype(int)

    clf = LGBMClassifier(**_CLF_PARAMS)
    clf.fit(
        X_train, y_train_play,
        sample_weight=w_train,
        eval_set=[(X_val, y_val_play)],
        eval_sample_weight=[w_val] if w_val is not None else None,
        categorical_feature=CATEGORICAL_FEATURES,
    )

    # ---------- 2. Conditional regressor on log(min) for played rows ----------
    played_train = y_train >= PLAY_THRESHOLD
    played_val   = y_val   >= PLAY_THRESHOLD
    X_tr_p, y_tr_p = X_train[played_train], y_train[played_train]
    X_va_p, y_va_p = X_val[played_val],     y_val[played_val]
    w_tr_p = w_train[played_train] if w_train is not None else None
    w_va_p = w_val[played_val]     if w_val   is not None else None

    reg = LGBMRegressor(objective="regression_l1", **_REG_PARAMS)
    reg.fit(
        X_tr_p, np.log(y_tr_p),
        sample_weight=w_tr_p,
        eval_set=[(X_va_p, np.log(y_va_p))],
        eval_sample_weight=[w_va_p] if w_va_p is not None else None,
        eval_metric="mae",
        categorical_feature=CATEGORICAL_FEATURES,
    )

    # ---------- 3. Quantile heads on log(min) for played rows ----------
    quantiles = {}
    for alpha in (0.20, 0.50, 0.80):
        qreg = LGBMRegressor(objective="quantile", alpha=alpha, **_REG_PARAMS)
        qreg.fit(
            X_tr_p, np.log(y_tr_p),
            sample_weight=w_tr_p,
            eval_set=[(X_va_p, np.log(y_va_p))],
            eval_sample_weight=[w_va_p] if w_va_p is not None else None,
            eval_metric="quantile",
            categorical_feature=CATEGORICAL_FEATURES,
        )
        quantiles[alpha] = qreg

    model = HurdleMinutesModel(
        classifier=clf, regressor=reg,
        feature_cols=MINUTES_FEATURES,
        categorical_cols=CATEGORICAL_FEATURES,
        quantile_regressors=quantiles,
    )

    # ---------- Evaluation ----------
    test_preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, test_preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, test_preds)))
    y_test_play = (y_test >= PLAY_THRESHOLD).astype(int)
    p_play = model.predict_p_play(X_test)
    try:
        auc = roc_auc_score(y_test_play, p_play)
    except ValueError:
        auc = float("nan")
    ll = log_loss(y_test_play, np.clip(p_play, 1e-6, 1 - 1e-6))
    print(f"  Minutes hurdle — Test MAE: {mae:.3f}  RMSE: {rmse:.3f}  "
          f"play AUC: {auc:.3f}  play logloss: {ll:.3f}")

    # Playoff-only slice
    po_mask = (X_test["is_playoffs"] == 1)
    if po_mask.sum() > 50:
        mae_po = mean_absolute_error(y_test[po_mask], test_preds[po_mask])
        print(f"  Playoff-only test MAE: {mae_po:.3f}  (n={int(po_mask.sum())})")

    # ---------- Persist ----------
    out_dir = MODELS_DIR / "minutes"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "lightgbm.pkl")
    (out_dir / "feature_cols.json").write_text(json.dumps(MINUTES_FEATURES))
    print(f"  Saved → {out_dir / 'lightgbm.pkl'}")

    try:
        pd.DataFrame({
            "feature":    reg.booster_.feature_name(),
            "importance": reg.feature_importances_,
        }).sort_values("importance", ascending=False).to_csv(
            out_dir / "feature_importance.csv", index=False
        )
    except Exception:
        pass

    return model


if __name__ == "__main__":
    train_minutes_model()
