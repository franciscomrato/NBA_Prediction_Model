"""Gambling P&L evaluation using 2021-22 as a clean holdout season.

Trains TwoLayerPropModel, QuantilePropModel, and the multi-quantile
QuantileEnsemble on every season *except* 2021-22, predicts on 2021-22 games,
joins predictions with BettingPros prop lines from
VinceDiR/Prop_Betting_Regression_Project (points props, 2021-22 season),
simulates 1-unit bets at the posted moneyline, and ranks models by net P&L.

The ensemble is included because it is the artifact today/ actually deploys;
without it the P&L table would validate only architectures that are not
shipped. It is retrained here rather than loaded, since the saved ensemble's
training split contains the 2021-22 season.

The 2021-22 holdout is guaranteed clean: split_dataset_holdout_season() puts
the entire season into the test split and touches nothing from it during
training or validation.

Usage:
    cd /path/to/NBA_Prediction_Model
    python models/gambling_eval.py
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import skew as compute_skew

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import MODELS_DIR, SPLIT_RANDOM_SEED  # noqa: E402
from features.assemble import (  # noqa: E402
    COMMON_FEATURES,
    TARGET_MAP,
    split_dataset_holdout_season,
)
from models.train import (  # noqa: E402
    ALPHA,
    MEAN_MODEL,
    QUANTILE_ALPHAS,
    QUANTILE_MODEL,
    VOL_MODEL,
    QuantileEnsemble,
    QuantilePropModel,
    TwoLayerPropModel,
    _build_preprocessor,
    _fit_pipeline,
    _fit_quantile_ensemble,
    _subsample_for_runtime,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HOLDOUT_SEASON = "2021-22"
GAMBLING_MODELS_DIR = MODELS_DIR.parent / "results_gambling"
BETTING_CSV_URLS = [
    "https://raw.githubusercontent.com/VinceDiR/Prop_Betting_Regression_Project/main/betting_data.csv",
    "https://raw.githubusercontent.com/VinceDiR/Prop_Betting_Regression_Project/master/betting_data.csv",
]
BETTING_CSV_CACHE = ROOT_DIR / "data" / "betting_data_2021_22.csv"

# Normalise team codes from betting CSV to NBA standard abbreviations
_TEAM_NORM: dict[str, str] = {
    "NOR": "NOP",
    "NO": "NOP",
    "GS": "GSW",
    "SA": "SAS",
    "NY": "NYK",
    "PHO": "PHX",
    "UTAH": "UTA",
    "BRK": "BKN",
    "BK": "BKN",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _norm_team(abbr: str) -> str:
    a = abbr.strip().upper()
    return _TEAM_NORM.get(a, a)


def _fname_key(full_name: str) -> str:
    """First token of a name, lowercase, periods stripped.

    'P.J. Tucker' → 'pj',  'LeBron James' → 'lebron',  ' Bogdan' → 'bogdan'
    """
    token = full_name.strip().split()[0]
    return token.replace(".", "").lower()


def _pnl_on_win(american_odds: float) -> float:
    """Profit per 1 unit staked for a winning bet at *american_odds*."""
    if american_odds < 0:
        return 100.0 / abs(american_odds)
    return float(american_odds) / 100.0


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_betting_data() -> pd.DataFrame:
    """Download (or load cached) BettingPros 2021-22 points prop lines."""
    if not BETTING_CSV_CACHE.exists():
        BETTING_CSV_CACHE.parent.mkdir(parents=True, exist_ok=True)
        downloaded = False
        for url in BETTING_CSV_URLS:
            try:
                print(f"  Downloading from {url} ...")
                with urllib.request.urlopen(url, timeout=30) as resp:
                    content = resp.read().decode("utf-8")
                BETTING_CSV_CACHE.write_text(content, encoding="utf-8")
                print(f"  Cached → {BETTING_CSV_CACHE}")
                downloaded = True
                break
            except urllib.error.HTTPError:
                continue
        if not downloaded:
            raise RuntimeError(
                "Could not download betting_data.csv.\n"
                "Manually download it from:\n"
                "  https://github.com/VinceDiR/Prop_Betting_Regression_Project\n"
                f"and save it to {BETTING_CSV_CACHE}"
            )

    df = pd.read_csv(BETTING_CSV_CACHE, index_col=0)
    df["Name"] = df["Name"].str.strip()
    df["fname_key"] = df["Name"].apply(_fname_key)
    df["team_norm"] = df["Team"].apply(_norm_team)
    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
    df["Line"] = pd.to_numeric(df["Line"], errors="coerce")
    df["Moneyline"] = pd.to_numeric(df["Moneyline"], errors="coerce").fillna(-115)
    df["Result"] = pd.to_numeric(df["Result"], errors="coerce")
    df = df.dropna(subset=["Line", "Result"]).reset_index(drop=True)
    # De-duplicate: keep one row per player-game
    df = df.drop_duplicates(subset=["Date", "fname_key", "team_norm"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def _train_holdout(master: pd.DataFrame) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Train TwoLayerPropModel and QuantilePropModel on non-2021-22 data.

    The holdout split is performed by split_dataset_holdout_season(), which
    puts every 2021-22 row into the test split and uses only other seasons for
    training and validation — no 2021-22 data touches training at any point.

    Returns
    -------
    predictions : {model_name: array of predictions on test set}
    test_df     : test-set metadata + actual pts + all prediction columns
    """
    prop = "points"
    target_col = TARGET_MAP[prop]

    # pred_min is a live-inference feature (projected minutes fetched at runtime)
    # and is not present in the historical master dataset — drop it here.
    features = [f for f in COMMON_FEATURES if f in master.columns]
    dropped = set(COMMON_FEATURES) - set(features)
    if dropped:
        print(f"  Note: dropping {sorted(dropped)} (not in master dataset)")

    required = [target_col] + features

    subset = (
        master.dropna(subset=[c for c in required if c in master.columns])
        .sort_values("game_date")
        .reset_index(drop=True)
    )

    X = subset[features].copy()
    y = subset[target_col].copy()
    meta = subset[[
        "game_id", "player_id", "player_name",
        "game_date", "season", "team_abbreviation",
    ]].copy()

    splits = split_dataset_holdout_season(X, y, meta, holdout_season=HOLDOUT_SEASON)
    X_train, y_train, _ = splits["train"]
    X_val,   y_val,   _ = splits["val"]
    X_test,  y_test,  meta_test = splits["test"]

    print(
        f"  Split — train: {len(X_train):,}  val: {len(X_val):,}  "
        f"test: {len(X_test):,}  (holdout: {HOLDOUT_SEASON})"
    )
    assert not meta_test["season"].eq(HOLDOUT_SEASON).eq(False).any(), \
        "Leakage detected: non-holdout rows in test set"

    preprocessor = _build_preprocessor(features)
    prop_dir = GAMBLING_MODELS_DIR / prop
    prop_dir.mkdir(parents=True, exist_ok=True)

    X_train_s, y_train_s, X_val_s, y_val_s = _subsample_for_runtime(
        X_train, y_train, X_val, y_val
    )

    # -------------------------------------------------------------------------
    # Model A: Two-layer (mean + vol + log-normal skew adjustment)
    # -------------------------------------------------------------------------
    print("\n  [A] Two-Layer Model")

    print("  [A.1] Fitting mean model (RMSE)...")
    mean_pipeline = _fit_pipeline(
        MEAN_MODEL, preprocessor,
        X_train_s, y_train_s,
        X_val_s, y_val_s,
    )

    train_residuals = y_train_s.values - mean_pipeline.predict(X_train_s)
    global_skewness = float(compute_skew(train_residuals))

    tier_skewness: dict[str, float] = {}
    if "season_avg_pts" in X_train_s.columns:
        tiers = TwoLayerPropModel._assign_tier(
            X_train_s["season_avg_pts"].fillna(0).values
        )
        for tier_name in TwoLayerPropModel.TIER_NAMES:
            mask = tiers == tier_name
            if mask.sum() >= 50:
                tier_skewness[tier_name] = float(compute_skew(train_residuals[mask]))
            else:
                tier_skewness[tier_name] = global_skewness
        skew_str = ", ".join(
            f"{t}={tier_skewness[t]:.3f}" for t in TwoLayerPropModel.TIER_NAMES
        )
        print(f"  Skewness by tier: {skew_str}  (global={global_skewness:.3f})")
    else:
        for t in TwoLayerPropModel.TIER_NAMES:
            tier_skewness[t] = global_skewness

    vol_y_train = pd.Series(np.abs(train_residuals), index=X_train_s.index)
    vol_y_val = pd.Series(
        np.abs(y_val_s.values - mean_pipeline.predict(X_val_s)), index=X_val_s.index
    )

    print("  [A.2] Fitting vol model (MAE on |residuals|)...")
    vol_pipeline = _fit_pipeline(
        VOL_MODEL, preprocessor,
        X_train_s, vol_y_train,
        X_val_s, vol_y_val,
    )

    two_layer = TwoLayerPropModel(
        mean_pipeline, vol_pipeline, ALPHA, tier_skewness, global_skewness
    )
    tl_preds = two_layer.predict(X_test)
    tl_mae = float(np.mean(np.abs(tl_preds - y_test.to_numpy())))
    print(f"    Test MAE: {tl_mae:.3f}")
    joblib.dump(two_layer, prop_dir / "two_layer.pkl")

    # -------------------------------------------------------------------------
    # Model B: Direct quantile regression
    # -------------------------------------------------------------------------
    print(f"\n  [B] Quantile Model (alpha={ALPHA})")

    print(f"  [B.1] Fitting quantile model (Quantile:alpha={ALPHA})...")
    q_pipeline = _fit_pipeline(
        QUANTILE_MODEL, preprocessor,
        X_train_s, y_train_s,
        X_val_s, y_val_s,
    )

    quantile = QuantilePropModel(q_pipeline, ALPHA)
    q_preds = quantile.predict(X_test)
    q_mae = float(np.mean(np.abs(q_preds - y_test.to_numpy())))
    print(f"    Test MAE: {q_mae:.3f}")
    joblib.dump(quantile, prop_dir / "quantile.pkl")

    # -------------------------------------------------------------------------
    # Model C: Multi-quantile ensemble — the artifact today/ actually deploys
    # -------------------------------------------------------------------------
    # Retrained from scratch here rather than loaded from models/results/.
    # The deployed ensemble's chronological training split spans 2018-19 through
    # 2023-24 and therefore contains the whole 2021-22 season, so scoring the
    # saved artifact on this holdout would be direct leakage. Fitting it with
    # the same _fit_quantile_ensemble() the pipeline uses keeps the architecture
    # identical while keeping 2021-22 entirely out of training.
    print(f"\n  [C] Multi-Quantile Ensemble ({len(QUANTILE_ALPHAS)} quantiles)")
    print(f"  [C.1] Fitting {len(QUANTILE_ALPHAS)} quantile pipelines...")
    ensemble = _fit_quantile_ensemble(
        preprocessor, X_train_s, y_train_s, X_val_s, y_val_s
    )

    # Point prediction is Q50, matching how the ensemble is scored in
    # benchmark_results.csv and keeping it comparable to models A and B here.
    ens_preds = ensemble.predict_median(X_test)
    ens_mae = float(np.mean(np.abs(ens_preds - y_test.to_numpy())))
    print(f"    Test MAE: {ens_mae:.3f}")
    joblib.dump(ensemble, prop_dir / "quantile_ensemble.pkl")

    # -------------------------------------------------------------------------
    # Build output DataFrame
    # -------------------------------------------------------------------------
    test_out = meta_test.reset_index(drop=True).copy()
    test_out["actual_pts"] = y_test.reset_index(drop=True)
    test_out["pred_two_layer"] = tl_preds
    test_out["pred_quantile"] = q_preds
    test_out["pred_quantile_ensemble"] = ens_preds

    return (
        {"two_layer": tl_preds, "quantile": q_preds, "quantile_ensemble": ens_preds},
        test_out,
    )


# ---------------------------------------------------------------------------
# Betting simulation
# ---------------------------------------------------------------------------

def _simulate_bets(
    preds: np.ndarray,
    lines: np.ndarray,
    actuals: np.ndarray,
    moneylines: np.ndarray,
    min_edge: float = 0.0,
) -> list[float]:
    """Return list of P&L values (one per resolved bet; ties/pushes excluded).

    Bet logic:
      |prediction - line| > min_edge  →  bet in the direction of the prediction
      otherwise                        →  skip (insufficient confidence)
    Outcome:
      actual > line  → over wins
      actual < line  → under wins
      actual == line → push, skip
    """
    pnl: list[float] = []
    for pred, line, actual, ml in zip(preds, lines, actuals, moneylines):
        edge = pred - line
        if edge > min_edge:
            bet_over = True
        elif edge < -min_edge:
            bet_over = False
        else:
            continue  # insufficient edge

        if actual > line:
            result_over = True
        elif actual < line:
            result_over = False
        else:
            continue  # push

        pnl.append(_pnl_on_win(ml) if (bet_over == result_over) else -1.0)
    return pnl


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    master_path = ROOT_DIR / "data" / "master_dataset.parquet"
    if not master_path.exists():
        raise FileNotFoundError(
            f"{master_path} not found. Run the main pipeline first."
        )

    print("Loading master dataset ...")
    master = pd.read_parquet(master_path)

    seasons_present = sorted(master["season"].unique()) if "season" in master.columns else []
    print(f"  Seasons in dataset: {seasons_present}")
    if HOLDOUT_SEASON not in seasons_present:
        raise ValueError(
            f"Holdout season {HOLDOUT_SEASON} not found in master dataset. "
            f"Available: {seasons_present}"
        )

    print("\nLoading BettingPros prop lines ...")
    betting = _load_betting_data()
    print(f"  {len(betting):,} prop lines  |  {betting['Date'].min()} → {betting['Date'].max()}")

    print(f"\n{'='*62}")
    print(f" Training — holdout: {HOLDOUT_SEASON}  |  prop: points")
    print(f" (2021-22 data is fully excluded from training and validation)")
    print(f"{'='*62}")
    predictions, test_df = _train_holdout(master)

    # --- Join predictions with betting lines ---
    test_df["game_date_str"] = pd.to_datetime(test_df["game_date"]).dt.strftime("%Y-%m-%d")
    test_df["fname_key"] = test_df["player_name"].apply(_fname_key)
    test_df["team_norm"] = test_df["team_abbreviation"].apply(_norm_team)

    bet_keys = (
        betting[["Date", "fname_key", "team_norm", "Line", "Moneyline", "Result"]]
        .rename(columns={"Date": "game_date_str"})
    )

    merged = test_df.merge(
        bet_keys,
        on=["game_date_str", "fname_key", "team_norm"],
        how="inner",
    )

    print(f"\nMatched {len(merged):,} rows  "
          f"({len(merged)/len(betting)*100:.1f}% of betting lines covered)")

    if merged.empty:
        print(
            "ERROR: No matches found between predictions and betting lines.\n"
            "Check team abbreviation normalization or name format in the CSV."
        )
        return

    # --- Simulate 1-unit bets for each model, with and without confidence filter ---
    lines = merged["Line"].to_numpy()
    actuals = merged["Result"].to_numpy()
    moneylines = merged["Moneyline"].to_numpy()

    EDGE_THRESHOLDS = [0.0, 1.0, 2.0, 3.0]

    MODEL_COLS = [
        ("two_layer", "pred_two_layer"),
        ("quantile", "pred_quantile"),
        ("quantile_ensemble", "pred_quantile_ensemble"),
    ]

    # --- Point-prediction accuracy on the matched rows ---------------------
    # Saved so the models can be compared directly against the sportsbook line
    # and the naive baselines in baseline_accuracy.csv, which are scored on this
    # exact row set. Previously these MAEs were printed and then lost.
    acc_rows = []
    for model_name, pred_col in MODEL_COLS:
        p = merged[pred_col].to_numpy(dtype=float)
        a = actuals.astype(float)
        valid = ~(np.isnan(p) | np.isnan(a))
        acc_rows.append({
            "predictor": model_name,
            "n_rows": int(valid.sum()),
            "mae": float(np.mean(np.abs(p[valid] - a[valid]))),
            "rmse": float(np.sqrt(np.mean((p[valid] - a[valid]) ** 2))),
        })
    acc_df = pd.DataFrame(acc_rows)
    print("\nPoint-prediction accuracy on the matched betting rows:")
    for r in acc_rows:
        print(f"  {r['predictor']:<20} MAE={r['mae']:.4f}  RMSE={r['rmse']:.4f}  (n={r['n_rows']:,})")

    results = []
    for model_name, pred_col in MODEL_COLS:
        preds = merged[pred_col].to_numpy()
        for min_edge in EDGE_THRESHOLDS:
            label = "all bets" if min_edge == 0.0 else f"edge >{min_edge:.0f}"
            pnl_list = _simulate_bets(preds, lines, actuals, moneylines, min_edge=min_edge)
            n = len(pnl_list)
            net = float(np.sum(pnl_list))
            wins = int(np.sum([p > 0 for p in pnl_list]))
            results.append({
                "model": model_name,
                "filter": label,
                "bets": n,
                "wins": wins,
                "losses": n - wins,
                "win_%": round(wins / n * 100, 1) if n else 0.0,
                "net_units": round(net, 2),
                "roi_%": round(net / n * 100, 2) if n else 0.0,
            })

    print(f"\n{'='*72}")
    print(f" BETTING SIMULATION  |  1 unit/bet  |  season: {HOLDOUT_SEASON}")
    print(f"{'='*72}")
    print(f"\n{'Model':<16}{'Filter':<18}{'Bets':>6}{'Wins':>6}{'Losses':>8}{'Win%':>7}{'Net Units':>11}{'ROI%':>8}")
    print("-" * 72)
    for r in results:
        print(
            f"{r['model']:<16}{r['filter']:<18}"
            f"{r['bets']:>6}{r['wins']:>6}{r['losses']:>8}"
            f"{r['win_%']:>7.1f}{r['net_units']:>11.2f}{r['roi_%']:>8.2f}"
        )

    GAMBLING_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GAMBLING_MODELS_DIR / "gambling_results.csv"
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")

    acc_path = GAMBLING_MODELS_DIR / "holdout_accuracy.csv"
    acc_df.to_csv(acc_path, index=False)
    print(f"Accuracy saved → {acc_path}")
    print(
        "\nNote: evaluation is points-only — BettingPros data covers one prop type.\n"
        "Break-even win rate at -115 juice: ~53.5%"
    )


if __name__ == "__main__":
    run()
