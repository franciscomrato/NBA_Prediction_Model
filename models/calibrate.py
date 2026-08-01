"""Probability calibration for NBA prop quantile ensemble models.

Fits one IsotonicRegression calibration map per stat on the validation set
(middle 20% of chronological data), then validates on the held-out test set.
Maps are saved alongside the stat model pickles as
    models/results/{prop}/calibration.pkl

Why isotonic, not Platt scaling:
    Tree-based quantile models have non-sigmoidal miscalibration patterns.
    Isotonic regression is non-parametric and monotone, which is the only
    hard constraint we need: a higher raw probability should always map to a
    higher calibrated one.

Run after training:
    python -m models.calibrate                  # calibrate all stats
    python -m models.calibrate --prop points    # calibrate one stat
    python -m models.calibrate --plot           # also save reliability diagrams
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MODELS_DIR, PROPS
from features.assemble import split_dataset
from models.train import QuantileEnsemble  # noqa: F401 — required for joblib unpickling

# Half-width (in stat units) around each player's median used to generate
# calibration threshold pairs. ±15 captures the full sportsbook line range
# for most players while keeping the dataset focused on betting-relevant probs.
_SWEEP_HALF_WIDTH = 15.0
_SWEEP_STEP = 0.5

# Global stat ceilings — prevents sweeping into impossible ranges.
_STAT_CEIL = {"points": 65.0, "rebounds": 30.0, "assists": 25.0}


# ---------------------------------------------------------------------------
# Building calibration pairs
# ---------------------------------------------------------------------------

def build_calibration_pairs(
    model: QuantileEnsemble,
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    prop: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (raw_prob, outcome) pairs from a data split for one prop.

    For each player-game, sweeps thresholds within ±15 stat units of that
    player's median in the split, producing ~60 pairs per game. Only the
    region around the median matters for betting, so this focuses calibration
    on props that will actually appear as sportsbook lines.

    Parameters
    ----------
    model : QuantileEnsemble
        Trained ensemble. predict_quantiles() is called once on the full X.
    X, y, meta : split from split_dataset()
    prop : "points" | "rebounds" | "assists"

    Returns
    -------
    raw_probs : shape (N,), float in [0, 1]
    outcomes  : shape (N,), int 0 or 1  (1 iff actual > threshold)
    """
    stat_ceil = _STAT_CEIL[prop]

    print(f"    Computing quantile predictions for {len(X):,} rows...")
    all_quantiles = model.predict_quantiles(X)  # (n_rows, n_alphas)
    alphas = np.array(model.alphas)

    # Per-player median across this split as the threshold sweep centre.
    player_medians: dict[Any, float] = (
        y.groupby(meta["player_id"]).median().to_dict()
    )
    global_median = float(y.median())

    raw_probs: list[float] = []
    outcomes: list[int] = []

    for i in range(len(X)):
        actual = float(y.iloc[i])
        pid = meta["player_id"].iloc[i]
        center = float(player_medians.get(pid, global_median))

        lo = max(_SWEEP_STEP, center - _SWEEP_HALF_WIDTH)
        hi = min(stat_ceil, center + _SWEEP_HALF_WIDTH)
        thresholds = np.arange(lo, hi + _SWEEP_STEP * 0.5, _SWEEP_STEP)

        q_vals = all_quantiles[i]
        for thresh in thresholds:
            cdf = float(np.interp(thresh, q_vals, alphas, left=0.0, right=1.0))
            raw_probs.append(float(np.clip(1.0 - cdf, 0.0, 1.0)))
            outcomes.append(1 if actual > thresh else 0)

    return np.array(raw_probs, dtype=np.float64), np.array(outcomes, dtype=np.int32)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def fit_calibrator(
    raw_probs: np.ndarray, outcomes: np.ndarray
) -> IsotonicRegression:
    """Fit an isotonic regression on (raw_prob, outcome) pairs."""
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(raw_probs, outcomes)
    return cal


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """Weighted average absolute gap between predicted prob and actual hit rate."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(probs)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        ece += mask.sum() / n * abs(probs[mask].mean() - outcomes[mask].mean())
    return float(ece)


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    return float(np.mean((probs - outcomes) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray, eps: float = 1e-7) -> float:
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(outcomes * np.log(p) + (1 - outcomes) * np.log(1 - p)))


def evaluate_calibration(
    calibrator: IsotonicRegression,
    raw_probs: np.ndarray,
    outcomes: np.ndarray,
    label: str = "",
) -> dict[str, float]:
    """Compute and print calibration metrics before and after applying the map."""
    cal_probs = np.clip(calibrator.predict(raw_probs), 0.01, 0.99)
    prefix = f"  [{label}] " if label else "  "

    raw_ece = expected_calibration_error(raw_probs, outcomes)
    cal_ece = expected_calibration_error(cal_probs, outcomes)
    raw_brier = brier_score(raw_probs, outcomes)
    cal_brier = brier_score(cal_probs, outcomes)
    raw_ll = log_loss(raw_probs, outcomes)
    cal_ll = log_loss(cal_probs, outcomes)

    print(f"{prefix}ECE:     raw={raw_ece:.4f}  calibrated={cal_ece:.4f}  (target <0.02)")
    print(f"{prefix}Brier:   raw={raw_brier:.4f}  calibrated={cal_brier:.4f}")
    print(f"{prefix}LogLoss: raw={raw_ll:.4f}  calibrated={cal_ll:.4f}")

    if cal_ece >= 0.03:
        print(
            f"{prefix}WARNING: ECE {cal_ece:.4f} ≥ 0.03 after calibration — "
            "treat EV outputs as directional only until this is below 0.03."
        )

    return {
        "raw_ece": raw_ece,
        "cal_ece": cal_ece,
        "raw_brier": raw_brier,
        "cal_brier": cal_brier,
        "raw_log_loss": raw_ll,
        "cal_log_loss": cal_ll,
    }


# ---------------------------------------------------------------------------
# Reliability diagram
# ---------------------------------------------------------------------------

def plot_reliability_diagram(
    calibrator: IsotonicRegression,
    raw_probs: np.ndarray,
    outcomes: np.ndarray,
    prop: str,
    out_dir: Path,
    n_bins: int = 10,
) -> None:
    """Save a reliability diagram comparing raw vs calibrated probabilities."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping reliability diagram.")
        return

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    cal_probs = np.clip(calibrator.predict(raw_probs), 0.0, 1.0)

    raw_rates: list[float] = []
    cal_rates: list[float] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        raw_mask = (raw_probs >= lo) & (raw_probs < hi)
        cal_mask = (cal_probs >= lo) & (cal_probs < hi)
        raw_rates.append(float(outcomes[raw_mask].mean()) if raw_mask.sum() > 0 else float("nan"))
        cal_rates.append(float(outcomes[cal_mask].mean()) if cal_mask.sum() > 0 else float("nan"))

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
    ax.plot(bin_centers, raw_rates, "o-", color="tab:red", label="Raw quantile probs")
    ax.plot(bin_centers, cal_rates, "o-", color="tab:blue", label="Calibrated probs")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Actual hit rate")
    ax.set_title(f"Reliability diagram — {prop}")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)

    out_path = out_dir / "calibration_reliability.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Reliability diagram → {out_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Main calibration routine per prop
# ---------------------------------------------------------------------------

def calibrate_prop(prop: str, plot: bool = False) -> dict[str, float]:
    """Fit, evaluate, and save the calibration map for one prop.

    Loads the trained ensemble and the Parquet dataset written by
    create_prop_datasets(), rebuilds the chronological val/test split,
    fits IsotonicRegression on val pairs, and evaluates on the test set.

    Returns a dict of metrics from the test set evaluation.
    """
    print(f"\n{'='*60}")
    print(f"Calibrating: {prop.upper()}")
    print(f"{'='*60}")

    model_path = MODELS_DIR / prop / "lightgbm.pkl"
    if not model_path.exists():
        print(f"  Model not found at {model_path}. Run pipeline.py first.")
        return {}

    data_path = ROOT / "data" / f"{prop}_dataset.parquet"
    if not data_path.exists():
        print(f"  Dataset not found at {data_path}. Run pipeline.py first.")
        return {}

    model: QuantileEnsemble = joblib.load(model_path)
    if not isinstance(model, QuantileEnsemble):
        print(f"  Loaded model is not a QuantileEnsemble — skipping.")
        return {}

    print(f"  Loading dataset from {data_path.name}...")
    df = pd.read_parquet(data_path)

    # Reconstruct X/y/meta matching create_prop_datasets() exactly.
    from today.features import COMMON_FEATURES

    target_cols = [c for c in df.columns if c.startswith("target_")]
    if not target_cols:
        print(f"  No target_* column in {data_path.name}.")
        return {}
    target_col = target_cols[0]

    meta_cols = [c for c in ["game_id", "player_id", "player_name", "game_date", "season"]
                 if c in df.columns]
    feat_cols = [c for c in COMMON_FEATURES if c in df.columns]

    X = df[feat_cols].copy()
    y = df[target_col].copy()
    meta = df[meta_cols].copy()

    splits = split_dataset(X, y, meta)
    X_val, y_val, meta_val = splits["val"]
    X_test, y_test, meta_test = splits["test"]

    print(f"  Val rows: {len(X_val):,}   Test rows: {len(X_test):,}")

    # ── Fit on validation set ──────────────────────────────────────────────
    print(f"\n  Building calibration pairs on val set...")
    val_probs, val_outcomes = build_calibration_pairs(model, X_val, y_val, meta_val, prop)
    print(f"  Calibration pairs: {len(val_probs):,}")

    print(f"\n  Fitting IsotonicRegression...")
    calibrator = fit_calibrator(val_probs, val_outcomes)

    # ── Validate on test set (never seen by model or calibrator) ──────────
    print(f"\n  Evaluating on test set ({len(X_test):,} rows)...")
    test_probs, test_outcomes = build_calibration_pairs(model, X_test, y_test, meta_test, prop)
    print(f"  Test evaluation pairs: {len(test_probs):,}\n")

    metrics = evaluate_calibration(calibrator, test_probs, test_outcomes, label=prop)

    # ── Persist ────────────────────────────────────────────────────────────
    out_dir = MODELS_DIR / prop
    out_path = out_dir / "calibration.pkl"
    joblib.dump(calibrator, out_path)
    print(f"\n  Saved → {out_path.relative_to(ROOT)}")

    if plot:
        plot_reliability_diagram(calibrator, test_probs, test_outcomes, prop, out_dir)

    return metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit probability calibration maps for NBA prop models."
    )
    parser.add_argument(
        "--prop",
        choices=PROPS,
        default=None,
        help="Calibrate a single stat (default: all three)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save reliability diagram PNGs alongside each calibration map",
    )
    args = parser.parse_args()

    props = [args.prop] if args.prop else PROPS
    all_metrics: dict[str, dict[str, float]] = {}
    for prop in props:
        all_metrics[prop] = calibrate_prop(prop, plot=args.plot)

    print("\n\n── Calibration summary (test-set ECE) " + "─" * 24)
    for prop, m in all_metrics.items():
        if not m:
            print(f"  {prop:10s}: skipped")
            continue
        cal_ece = m.get("cal_ece", 1.0)
        raw_ece = m.get("raw_ece", 1.0)
        status = "OK" if cal_ece < 0.02 else "MARGINAL" if cal_ece < 0.03 else "POOR"
        print(
            f"  {prop:10s}: raw ECE={raw_ece:.4f} → calibrated ECE={cal_ece:.4f}  [{status}]"
        )

    # Persist so the numbers survive the run — otherwise they only exist in
    # this terminal's scrollback and cannot be cited anywhere.
    rows = [{"prop": prop, **m} for prop, m in all_metrics.items() if m]
    if rows:
        out_path = MODELS_DIR / "calibration_metrics.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"\nSaved calibration metrics → {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
