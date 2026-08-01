"""Naive baselines for the prop models and the gambling backtest.

Without a baseline, an MAE of 4.53 points or an ROI of 5.18% is an
uninterpretable number. This script produces the two reference points the
model results should be read against:

  1. Benchmark split — season-average and 5-game rolling average as
     predictors, scored on the *same* chronological test split and with the
     *same* metric functions as models/train.py, so the rows drop straight
     into benchmark_results.csv's frame of reference.

  2. 2021-22 gambling holdout — the sportsbook line itself as a predictor
     (how accurate is the market you are betting against?), plus a
     season-average bettor run through the identical bet simulator at the
     identical edge thresholds.

The merge against BettingPros lines reuses gambling_eval's own loaders and
split so the row universe is identical by construction rather than
reimplemented here.

Usage:
    python -m models.baseline_eval
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import MODELS_DIR, PROPS  # noqa: E402
from features.assemble import (  # noqa: E402
    COMMON_FEATURES,
    TARGET_MAP,
    split_dataset,
    split_dataset_holdout_season,
)
from models.evaluate import compute_metrics, compute_skew_metrics  # noqa: E402
from models.gambling_eval import (  # noqa: E402
    HOLDOUT_SEASON,
    GAMBLING_MODELS_DIR,
    _fname_key,
    _load_betting_data,
    _norm_team,
    _simulate_bets,
)

EDGE_THRESHOLDS = [0.0, 1.0, 2.0, 3.0]


# ---------------------------------------------------------------------------
# Part 1 — baselines on the benchmark chronological test split
# ---------------------------------------------------------------------------

def benchmark_baselines() -> pd.DataFrame:
    """Score trivial predictors on the same test split as benchmark_results.csv."""
    from today.features import COMMON_FEATURES as _CF  # same import train-side uses

    rows: list[dict] = []

    for prop in PROPS:
        data_path = ROOT_DIR / "data" / f"{prop}_dataset.parquet"
        if not data_path.exists():
            print(f"  {prop}: dataset missing at {data_path} — skipping")
            continue

        df = pd.read_parquet(data_path)
        target_cols = [c for c in df.columns if c.startswith("target_")]
        if not target_cols:
            print(f"  {prop}: no target_* column — skipping")
            continue
        target_col = target_cols[0]
        suffix = TARGET_MAP[prop]

        meta_cols = [
            c for c in ["game_id", "player_id", "player_name", "game_date", "season"]
            if c in df.columns
        ]
        feat_cols = [c for c in _CF if c in df.columns]

        X = df[feat_cols].copy()
        y = df[target_col].copy()
        meta = df[meta_cols].copy()

        splits = split_dataset(X, y, meta)
        X_test, y_test, _ = splits["test"]

        baselines = {
            "baseline-season-avg": f"season_avg_{suffix}",
            "baseline-roll5": f"roll5_{suffix}",
        }

        for label, col in baselines.items():
            if col not in X_test.columns:
                print(f"  {prop}: {col} not in features — skipping {label}")
                continue
            preds = X_test[col].to_numpy(dtype=float)
            valid = ~np.isnan(preds)
            if not valid.all():
                print(
                    f"  {prop}/{label}: {(~valid).sum():,} NaN predictions "
                    f"excluded from {len(preds):,} test rows"
                )
            y_v = y_test.to_numpy(dtype=float)[valid]
            p_v = preds[valid]

            m = compute_metrics(pd.Series(y_v), p_v)
            s = compute_skew_metrics(pd.Series(y_v), p_v)
            rows.append({
                "prop": prop,
                "model": label,
                "n_test_rows": int(valid.sum()),
                "test_mae": m["mae"],
                "test_rmse": m["rmse"],
                "test_over_rate": s["over_rate"],
                "test_star_mae": s["star_mae"],
                "test_role_mae": s["role_mae"],
                "test_upside_capture": s["upside_capture"],
            })
            print(f"  {prop:10s} {label:22s} MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Part 2 — baselines on the 2021-22 gambling holdout
# ---------------------------------------------------------------------------

def _holdout_merged() -> pd.DataFrame:
    """Rebuild the exact prediction/betting-line merge gambling_eval uses.

    No model is fitted: the row universe is determined entirely by the same
    dropna + holdout split + inner join, so the baselines are scored on the
    identical bets the model results in gambling_results.csv were scored on.
    """
    master_path = ROOT_DIR / "data" / "master_dataset.parquet"
    if not master_path.exists():
        raise FileNotFoundError(f"{master_path} not found. Run the main pipeline first.")

    master = pd.read_parquet(master_path)
    target_col = TARGET_MAP["points"]

    features = [f for f in COMMON_FEATURES if f in master.columns]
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
    X_test, y_test, meta_test = splits["test"]

    test_out = meta_test.reset_index(drop=True).copy()
    test_out["actual_pts"] = y_test.reset_index(drop=True)
    test_out["season_avg_pts"] = X_test["season_avg_pts"].reset_index(drop=True)
    test_out["roll5_pts"] = X_test["roll5_pts"].reset_index(drop=True)

    test_out["game_date_str"] = pd.to_datetime(test_out["game_date"]).dt.strftime("%Y-%m-%d")
    test_out["fname_key"] = test_out["player_name"].apply(_fname_key)
    test_out["team_norm"] = test_out["team_abbreviation"].apply(_norm_team)

    betting = _load_betting_data()
    bet_keys = (
        betting[["Date", "fname_key", "team_norm", "Line", "Moneyline", "Result"]]
        .rename(columns={"Date": "game_date_str"})
    )

    merged = test_out.merge(
        bet_keys, on=["game_date_str", "fname_key", "team_norm"], how="inner"
    )
    print(f"  Matched {len(merged):,} rows against {len(betting):,} betting lines")
    return merged


def gambling_baselines(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accuracy and P&L for naive predictors on the 2021-22 holdout bets."""
    actuals = merged["Result"].to_numpy(dtype=float)
    lines = merged["Line"].to_numpy(dtype=float)
    moneylines = merged["Moneyline"].to_numpy(dtype=float)

    # --- Accuracy: how good is each predictor at the raw points number? ---
    acc_rows: list[dict] = []
    predictors = {
        "sportsbook-line": lines,
        "baseline-season-avg": merged["season_avg_pts"].to_numpy(dtype=float),
        "baseline-roll5": merged["roll5_pts"].to_numpy(dtype=float),
    }
    for label, preds in predictors.items():
        valid = ~(np.isnan(preds) | np.isnan(actuals))
        m = compute_metrics(pd.Series(actuals[valid]), preds[valid])
        acc_rows.append({
            "predictor": label,
            "n_rows": int(valid.sum()),
            "mae": m["mae"],
            "rmse": m["rmse"],
        })
        print(f"  {label:22s} MAE={m['mae']:.4f}  RMSE={m['rmse']:.4f}  (n={valid.sum():,})")

    # --- P&L: a naive bettor run through the identical simulator ---
    # The sportsbook line is excluded here: as a predictor it equals the line,
    # so edge is identically zero and no bet is ever placed.
    pnl_rows: list[dict] = []
    for label in ("baseline-season-avg", "baseline-roll5"):
        preds = predictors[label]
        for min_edge in EDGE_THRESHOLDS:
            bet_label = "all bets" if min_edge == 0.0 else f"edge >{min_edge:.0f}"
            pnl_list = _simulate_bets(preds, lines, actuals, moneylines, min_edge=min_edge)
            n = len(pnl_list)
            net = float(np.sum(pnl_list))
            wins = int(np.sum([p > 0 for p in pnl_list]))
            pnl_rows.append({
                "model": label,
                "filter": bet_label,
                "bets": n,
                "wins": wins,
                "losses": n - wins,
                "win_%": round(wins / n * 100, 1) if n else 0.0,
                "net_units": round(net, 2),
                "roi_%": round(net / n * 100, 2) if n else 0.0,
            })

    return pd.DataFrame(acc_rows), pd.DataFrame(pnl_rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    print("=" * 62)
    print(" Baseline 1 — benchmark chronological test split")
    print("=" * 62)
    bench = benchmark_baselines()
    if not bench.empty:
        out = MODELS_DIR / "baseline_results.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        bench.to_csv(out, index=False)
        print(f"\nSaved → {out}")

    print("\n" + "=" * 62)
    print(f" Baseline 2 — {HOLDOUT_SEASON} gambling holdout")
    print("=" * 62)
    merged = _holdout_merged()
    acc, pnl = gambling_baselines(merged)

    print(f"\n{'Model':<22}{'Filter':<14}{'Bets':>7}{'Win%':>8}{'Net':>10}{'ROI%':>8}")
    print("-" * 69)
    for r in pnl.to_dict("records"):
        print(
            f"{r['model']:<22}{r['filter']:<14}{r['bets']:>7}"
            f"{r['win_%']:>8.1f}{r['net_units']:>10.2f}{r['roi_%']:>8.2f}"
        )

    GAMBLING_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    acc_out = GAMBLING_MODELS_DIR / "baseline_accuracy.csv"
    pnl_out = GAMBLING_MODELS_DIR / "baseline_gambling_results.csv"
    acc.to_csv(acc_out, index=False)
    pnl.to_csv(pnl_out, index=False)
    print(f"\nSaved → {acc_out}")
    print(f"Saved → {pnl_out}")


if __name__ == "__main__":
    run()
