"""Model evaluation utilities."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import MODELS_DIR, PROPS


def compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae": mae,
        "rmse": rmse,
    }


def compute_skew_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    alpha: float = 0.55,
) -> dict[str, float]:
    """Compute metrics that reveal how well a model handles right-skew.

    Returns
    -------
    over_rate : float
        Fraction of actuals that exceed the prediction.  For a perfectly
        calibrated alpha-quantile model this should equal ``1 - alpha``
        (0.45 for alpha=0.55).
    star_mae : float
        MAE on rows where actual >= 25 (star-level scoring games).
    role_mae : float
        MAE on rows where actual < 25.
    upside_capture : float
        Mean signed error (actual - pred) on games where actual >= 25.
        Positive = model under-predicts stars (missing upside).
        Near-zero or slightly negative = good calibration.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)

    over_rate = float(np.mean(y_t > y_p))

    star_mask = y_t >= 25
    role_mask = ~star_mask

    star_mae = float(mean_absolute_error(y_t[star_mask], y_p[star_mask])) if star_mask.any() else 0.0
    role_mae = float(mean_absolute_error(y_t[role_mask], y_p[role_mask])) if role_mask.any() else 0.0

    upside_capture = float(np.mean(y_t[star_mask] - y_p[star_mask])) if star_mask.any() else 0.0

    return {
        "over_rate": over_rate,
        "star_mae": star_mae,
        "role_mae": role_mae,
        "upside_capture": upside_capture,
    }


def print_comparison(
    prop: str,
    labels: list[str],
    metrics_list: list[dict[str, float]],
    skew_list: list[dict[str, float]],
) -> None:
    """Print a side-by-side comparison table for two model variants."""
    print(f"\n  {'─' * 60}")
    print(f"  {'Metric':<22}", end="")
    for label in labels:
        print(f"  {label:>16}", end="")
    print()
    print(f"  {'─' * 60}")

    rows = [
        ("MAE", "mae"),
        ("RMSE", "rmse"),
        ("Over-rate (want ~.45)", "over_rate"),
        ("Star MAE (≥25 pts)", "star_mae"),
        ("Role MAE (<25 pts)", "role_mae"),
        ("Star bias (>0 = under)", "upside_capture"),
    ]
    for label, key in rows:
        print(f"  {label:<22}", end="")
        for m, s in zip(metrics_list, skew_list):
            val = m.get(key) or s.get(key)
            if val is not None:
                print(f"  {val:>16.3f}", end="")
            else:
                print(f"  {'---':>16}", end="")
        print()

    # Highlight winner
    if len(metrics_list) == 2:
        mae_0, mae_1 = metrics_list[0]["mae"], metrics_list[1]["mae"]
        star_0, star_1 = skew_list[0]["star_mae"], skew_list[1]["star_mae"]
        winners = []
        if mae_0 < mae_1:
            winners.append(f"overall MAE ({labels[0]})")
        elif mae_1 < mae_0:
            winners.append(f"overall MAE ({labels[1]})")
        if star_0 < star_1:
            winners.append(f"star MAE ({labels[0]})")
        elif star_1 < star_0:
            winners.append(f"star MAE ({labels[1]})")
        if winners:
            print(f"  → Better: {', '.join(winners)}")
    print(f"  {'─' * 60}")


def save_feature_importances(
    pipeline,
    model_name: str,
    feature_names: list[str],
    prop: str,
) -> None:
    """Persist feature importances for tree-based models where available."""
    model = pipeline.named_steps[model_name]
    if not hasattr(model, "feature_importances_"):
        return

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    out_dir = MODELS_DIR / prop
    out_dir.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(out_dir / f"{model_name}_feature_importance.csv", index=False)


def plot_test_predictions(
    y_true: pd.Series,
    y_pred: np.ndarray,
    prop: str,
    mae: float,
) -> None:
    """Save a 2-D count heatmap of rounded-predicted vs actual (integer) values.

    Because the targets are integers, a scatter plot produces an unreadable
    overplotted blob. A heatmap cell (x, y) shows how many test-set games had
    actual value x and a rounded prediction of y, making bias and spread
    immediately visible. Colour is log-scaled so rare extreme values don't
    wash out the dense centre.
    """
    actual = np.asarray(y_true, dtype=int)
    predicted = np.round(y_pred).astype(int)

    # Clip range to 99.5th percentile so sparse extremes don't stretch the axes.
    lo = 0
    hi = int(np.percentile(np.concatenate([actual, predicted]), 99.5)) + 1

    # Bins centred on each integer: edges at n-0.5, n+0.5
    bins = np.arange(lo - 0.5, hi + 1.5, 1.0)
    H, xedges, yedges = np.histogram2d(actual, predicted, bins=[bins, bins])

    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        H.T,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        aspect="equal",
        cmap="Blues",
        norm=matplotlib.colors.LogNorm(vmin=1, vmax=H.max()),
        interpolation="nearest",
    )

    # Perfect-prediction diagonal
    ax.plot([lo, hi], [lo, hi], color="crimson", linewidth=1.5,
            linestyle="--", label="Perfect prediction")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Game count (log scale)", fontsize=11)

    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(lo - 0.5, hi + 0.5)
    ax.set_xlabel(f"Actual {prop.capitalize()}", fontsize=13)
    ax.set_ylabel(f"Predicted {prop.capitalize()} (rounded)", fontsize=13)
    ax.set_title(
        f"{prop.capitalize()} — Test Set: Predicted vs Actual\nMAE = {mae:.3f}",
        fontsize=14,
    )
    ax.legend(fontsize=11)

    out_dir = MODELS_DIR / prop
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "test_predictions_plot.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot → {out_path}")


def save_results(results_df: pd.DataFrame) -> None:
    """Save benchmark CSV and print a compact per-prop summary table."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "benchmark_results.csv"
    results_df.to_csv(out_path, index=False)
    print(f"Saved benchmark results to {out_path}")

    for prop in PROPS:
        subset = results_df[results_df["prop"] == prop].copy()
        if subset.empty:
            continue
        subset = subset.sort_values("test_mae")
        # Use whatever columns are available.
        desired = ["model", "val_mae", "test_mae", "val_rmse", "test_rmse",
                    "test_over_rate", "test_star_mae", "test_upside_capture"]
        columns = [c for c in desired if c in subset.columns]
        print("\n" + "=" * 60)
        print(f"RESULTS: {prop.upper()}")
        print("=" * 60)
        print(subset[columns].to_string(index=False))
