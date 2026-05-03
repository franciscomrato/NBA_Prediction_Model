"""Load trained models and generate predictions for today's players."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.train import QuantileEnsemble  # noqa: F401 — required for joblib unpickling
from today.features import COMMON_FEATURES

MODELS_DIR = ROOT / "models" / "results"

PROPS = ["points", "rebounds", "assists"]


# ---------------------------------------------------------------------------
# Distributional prediction container
# ---------------------------------------------------------------------------

@dataclass
class QuantilePrediction:
    """Distributional prediction for one player, one stat.

    Attributes
    ----------
    alphas : np.ndarray
        Quantile levels, e.g. [0.05, 0.15, …, 0.95].
    values : np.ndarray
        Predicted stat value at each quantile level.
    calibrator : IsotonicRegression or None
        Loaded from models/results/{prop}/calibration.pkl. When set,
        prob_at_least() returns calibrated probabilities. Access
        raw_prob_at_least() for the uncalibrated value (diagnostics only).
    """

    alphas: np.ndarray
    values: np.ndarray
    calibrator: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        # Repair any quantile crossings: enforce monotone non-decreasing.
        self.values = np.maximum.accumulate(np.clip(self.values, 0, None))

    def raw_prob_at_least(self, threshold: float) -> float:
        """Uncalibrated P(stat ≥ threshold). For diagnostics only."""
        cdf = np.interp(float(threshold), self.values, self.alphas, left=0.0, right=1.0)
        return float(np.clip(1.0 - cdf, 0.01, 0.99))

    def prob_at_least(self, threshold: float) -> float:
        """P(stat ≥ threshold), calibrated if a map is loaded.

        All EV calculations must go through this method. Use raw_prob_at_least()
        only for diagnostics — never for EV math.
        """
        raw = self.raw_prob_at_least(threshold)
        if self.calibrator is not None:
            cal = float(self.calibrator.predict([raw])[0])
            return float(np.clip(cal, 0.01, 0.99))
        return raw

    @property
    def median(self) -> float:
        """Q50 predicted stat value."""
        return float(np.interp(0.5, self.alphas, self.values))
_PRED_COL = {"points": "pred_pts", "rebounds": "pred_reb", "assists": "pred_ast"}
_STAT_PREFIX = {"points": "pts", "rebounds": "reb", "assists": "ast"}

# Common alt-line thresholds shown in the CLI probability tables.
ALT_THRESHOLDS: dict[str, list[int]] = {
    "points":   [10, 15, 20, 25, 30, 35],
    "rebounds": [4, 6, 8, 10, 12],
    "assists":  [4, 6, 8, 10],
}


def load_models() -> dict[str, Any]:
    """
    Load trained models for each prop.

    Returns a dict: {"points": model, "rebounds": model, "assists": model}
    Missing model files are silently skipped with a warning.
    """
    models: dict[str, Any] = {}
    for prop in PROPS:
        path = MODELS_DIR / prop / "lightgbm.pkl"
        if path.exists():
            models[prop] = joblib.load(path)
        else:
            print(f"  Warning: no trained model at {path}. Run pipeline.py first.")
    return models


def load_calibration_maps() -> dict[str, Any]:
    """Load IsotonicRegression calibration maps for each prop.

    Returns a dict mapping prop → calibrator for each map found on disk.
    If no maps are present (calibrate.py hasn't been run), returns {}.
    The CLI warns the user in that case so probabilities are not silently
    passed through uncalibrated.
    """
    maps: dict[str, Any] = {}
    for prop in PROPS:
        path = MODELS_DIR / prop / "calibration.pkl"
        if path.exists():
            maps[prop] = joblib.load(path)
    return maps


def predict(
    features_df: pd.DataFrame,
    models: dict[str, Any],
    calibration_maps: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """
    Run each model over features_df and attach prediction columns.

    For QuantileEnsemble models, also attaches calibrated probability columns
    for alt-line thresholds (e.g. pts_prob_20 = P(pts >= 20)).

    Input:  DataFrame that includes at least the COMMON_FEATURES columns.
    Output: Same DataFrame with added pred_pts/reb/ast and probability columns.
    """
    out = features_df.copy()
    X = features_df.reindex(columns=COMMON_FEATURES)

    for prop, model in models.items():
        col = _PRED_COL[prop]
        prefix = _STAT_PREFIX[prop]
        calibrator = (calibration_maps or {}).get(prop)
        try:
            if isinstance(model, QuantileEnsemble):
                # Compute quantiles once; derive median and all threshold probs from them.
                quantiles = model.predict_quantiles(X)  # (n_samples, n_alphas)
                median_idx = model.alphas.index(0.50)
                out[col] = np.round(quantiles[:, median_idx], 1)

                alphas_arr = np.array(model.alphas)
                for threshold in ALT_THRESHOLDS.get(prop, []):
                    probs = np.array([
                        1.0 - np.interp(
                            float(threshold), quantiles[i], alphas_arr,
                            left=0.0, right=1.0,
                        )
                        for i in range(len(quantiles))
                    ])
                    probs = np.clip(probs, 0.0, 1.0)
                    if calibrator is not None:
                        probs = np.clip(calibrator.predict(probs), 0.0, 1.0)
                    out[f"{prefix}_prob_{threshold}"] = probs
            else:
                preds = model.predict(X)
                out[col] = np.round(preds, 1)
        except Exception as exc:
            print(f"  Warning: prediction failed for {prop}: {exc}")
            out[col] = None

    return out


def predict_quantiles(
    models: dict[str, Any],
    feature_row: pd.DataFrame,
    calibration_maps: dict[str, Any] | None = None,
) -> dict[str, QuantilePrediction]:
    """Compute distributional predictions for a single player row.

    Only stats backed by a QuantileEnsemble model are included in the output.
    Non-ensemble legacy models are silently skipped.

    Each returned QuantilePrediction has its calibrator attached when a map is
    available, so prob_at_least() returns calibrated probabilities automatically.

    Parameters
    ----------
    models :
        Dict mapping prop name → loaded model object.
    feature_row :
        Single-row (or few-row) DataFrame with COMMON_FEATURES columns.
    calibration_maps :
        Dict mapping prop name → IsotonicRegression calibrator. If None or
        missing a prop, that prop's QuantilePrediction is uncalibrated.

    Returns
    -------
    dict mapping stat name → QuantilePrediction
    """
    X = feature_row.reindex(columns=COMMON_FEATURES)
    result: dict[str, QuantilePrediction] = {}

    for prop, model in models.items():
        if not isinstance(model, QuantileEnsemble):
            continue
        try:
            q_matrix = model.predict_quantiles(X)  # (n_samples, n_alphas)
            result[prop] = QuantilePrediction(
                alphas=np.array(model.alphas),
                values=q_matrix[0],
                calibrator=(calibration_maps or {}).get(prop),
            )
        except Exception as exc:
            print(f"  Warning: quantile prediction failed for {prop}: {exc}")

    return result
