"""Model training for points/rebounds/assists props using CatBoost.

Two-layer architecture
----------------------
Layer 1 — Mean model   : MSE regression → predicts E[y | X]
Layer 2 — Vol model    : MAE regression on |residuals| → predicts conditional scale

Combination (TwoLayerPropModel.predict)
---------------------------------------
The two outputs are combined using a log-normal quantile formula that naturally
handles the right-skew of NBA stat distributions:

    cv_sq       = (sigma / mu) ** 2
    log_sigma   = sqrt(log(1 + cv_sq))        # log-normal spread
    log_mu      = log(mu) - log_sigma**2 / 2  # log-normal centre
    skew_adj    = max(skewness, 0) * log_sigma / 6   # upside premium for right-skew
    pred        = exp(log_mu + z * log_sigma + skew_adj)

where z = norm.ppf(alpha).

Why this addresses star under-prediction
-----------------------------------------
Stars have genuinely higher conditional volatility (sigma). The vol model
learns this, so their log_sigma is larger, which:
  1. Pushes the alpha-quantile further above their mean (via z * log_sigma)
  2. Amplifies the skewness premium (skew_adj ∝ log_sigma)

Additionally, skewness is now *player-aware*: computed per usage tier
(role < 12 ppg, mid 12-22, star ≥ 22) so that high-usage players — whose
residuals are genuinely more right-skewed — receive a larger upside premium.
Average players with low sigma and lower skew receive only a small adjustment.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import norm
from scipy.stats import skew as compute_skew
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import MODELS_DIR, PROPS
from features.assemble import split_dataset
from models.evaluate import (
    compute_metrics,
    compute_skew_metrics,
    plot_test_predictions,
    print_comparison,
    save_feature_importances,
)


BOOL_FEATURES = [
    "is_home",
    "star_absent",
    "pg_absent",
    "is_playoffs",
]

MAX_TRAIN_ROWS = 150_000
MAX_VAL_ROWS = 75_000

# Target quantile for final predictions.
# At 0.55 the skew premium provides a modest upside lift for stars;
# raising to 0.60–0.65 increases the separation between stars and average players.
ALPHA = 0.55
QUANTILE_ALPHAS = [0.05, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.95]


def _make_quantile_model(alpha: float) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function=f"Quantile:alpha={alpha}",
        iterations=600,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=1.0,
        min_data_in_leaf=20,
        bootstrap_type="Bernoulli",
        subsample=0.8,
        thread_count=-1,
        random_seed=42,
        od_type="Iter",
        od_wait=50,
        verbose=False,
    )


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Quantile regression — single model that directly learns the conditional
# alpha-quantile, handling right-skew end-to-end without manual adjustment.
# ---------------------------------------------------------------------------

QUANTILE_MODEL = CatBoostRegressor(
    loss_function=f"Quantile:alpha={ALPHA}",
    iterations=600,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=1.0,
    min_data_in_leaf=20,
    bootstrap_type="Bernoulli",
    subsample=0.8,
    thread_count=-1,
    random_seed=42,
    od_type="Iter",
    od_wait=50,
    verbose=False,
)


class QuantilePropModel:
    """Single-model quantile regression predictor.

    Unlike TwoLayerPropModel, this learns the conditional quantile directly
    via CatBoost's Quantile loss.  No manual log-normal or skewness
    adjustment is needed — the loss function naturally captures the
    asymmetry in the data.
    """

    def __init__(self, pipeline: Pipeline, alpha: float) -> None:
        self.pipeline = pipeline
        self.alpha = alpha

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.maximum(self.pipeline.predict(X), 0.0)


class QuantileEnsemble:
    """Holds N fitted quantile pipelines and exposes CDF/probability queries.

    Each pipeline is a full sklearn Pipeline([preprocessor, model]) so each
    artifact is self-contained and retrainable independently.
    """

    def __init__(self, alphas: list[float]) -> None:
        self.alphas = alphas
        self.pipelines: dict[float, Pipeline] = {}

    def predict_quantiles(self, X) -> np.ndarray:
        """Returns array of shape (n_samples, n_alphas) with predicted quantile values."""
        preds = np.column_stack([
            self.pipelines[a].predict(X) for a in self.alphas
        ])
        # Enforce monotonicity — quantile crossing is common in separately-fit regressors.
        preds = np.sort(preds, axis=1)
        # Clip to non-negative — pts/reb/ast can't be negative.
        preds = np.clip(preds, 0, None)
        return preds

    def predict_median(self, X) -> np.ndarray:
        """Point prediction = Q50."""
        idx = self.alphas.index(0.50)
        return self.predict_quantiles(X)[:, idx]

    def prob_at_least(self, X, thresholds) -> np.ndarray:
        """P(stat >= threshold) via linear interpolation on the empirical CDF.

        `thresholds` is a scalar or array of shape (n_samples,).
        Returns array of shape (n_samples,) with probabilities in [0, 1].
        """
        quantiles = self.predict_quantiles(X)
        alphas = np.array(self.alphas)

        thresholds = np.atleast_1d(np.asarray(thresholds, dtype=float))
        if thresholds.shape[0] == 1 and quantiles.shape[0] > 1:
            thresholds = np.full(quantiles.shape[0], float(thresholds[0]))

        probs = np.empty(quantiles.shape[0])
        for i in range(quantiles.shape[0]):
            # CDF at q_vals[j] is alphas[j]; interp to find CDF(t), then P(>=t) = 1 - CDF(t).
            cdf_at_t = np.interp(thresholds[i], quantiles[i], alphas, left=0.0, right=1.0)
            probs[i] = 1.0 - cdf_at_t
        return np.clip(probs, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Two-layer architecture (existing baseline)
# ---------------------------------------------------------------------------

MEAN_MODEL = CatBoostRegressor(
    loss_function="RMSE",         # L2 / MSE → predicts E[y | X]
    iterations=500,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=1.0,
    min_data_in_leaf=20,          # softer regularisation than heavy l2 — prevents
                                  # shrinkage on rare high-usage feature combos while
                                  # still requiring a reasonable sample in each leaf
    bootstrap_type="Bernoulli",
    subsample=0.8,
    thread_count=-1,
    random_seed=42,
    od_type="Iter",               # early stopping via overfitting detector
    od_wait=50,
    verbose=False,
)

VOL_MODEL = CatBoostRegressor(
    loss_function="MAE",          # L1 / MAE on |residuals| → predicts conditional scale
    iterations=300,
    learning_rate=0.05,
    depth=4,                      # shallower — volatility signal is simpler
    l2_leaf_reg=3.0,              # more regularisation than the mean model
    bootstrap_type="Bernoulli",
    subsample=0.8,
    thread_count=-1,
    random_seed=42,
    od_type="Iter",
    od_wait=50,
    verbose=False,
)


# ---------------------------------------------------------------------------
# Combined model wrapper
# ---------------------------------------------------------------------------

class TwoLayerPropModel:
    """Combines a mean pipeline and a volatility pipeline into a single predictor.

    The combined prediction is a log-normal quantile with an upside premium
    for right-skewed distributions (see module docstring for full formula).

    Skewness is now *player-aware*: computed per usage tier during training
    so that high-usage stars (who have genuinely higher right-skew) receive
    a larger upside premium than role players.
    """

    # Tier boundaries based on season_avg_pts (the feature available at both
    # training and inference time).  Thresholds roughly correspond to:
    #   role  < 12 ppg — bench / low-minute players
    #   mid   12-22 ppg — solid starters
    #   star  >= 22 ppg — primary scorers / All-Star calibre
    TIER_EDGES: list[float] = [12.0, 22.0]
    TIER_NAMES: list[str] = ["role", "mid", "star"]

    def __init__(
        self,
        mean_pipeline: Pipeline,
        vol_pipeline: Pipeline,
        alpha: float,
        tier_skewness: dict[str, float],
        global_skewness: float,
    ) -> None:
        self.mean_pipeline = mean_pipeline
        self.vol_pipeline = vol_pipeline
        self.alpha = alpha
        self.tier_skewness = tier_skewness
        self.global_skewness = global_skewness  # fallback
        self._z = float(norm.ppf(alpha))

    @staticmethod
    def _assign_tier(season_avg_pts: np.ndarray) -> np.ndarray:
        """Map season_avg_pts values to tier names."""
        tiers = np.full(len(season_avg_pts), "role", dtype=object)
        tiers[season_avg_pts >= TwoLayerPropModel.TIER_EDGES[0]] = "mid"
        tiers[season_avg_pts >= TwoLayerPropModel.TIER_EDGES[1]] = "star"
        return tiers

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        mu = np.maximum(self.mean_pipeline.predict(X), 1e-6)
        sigma = np.maximum(self.vol_pipeline.predict(X), 1e-6)

        # Log-normal parameterisation from (mu, sigma)
        cv_sq = (sigma / mu) ** 2
        log_sigma = np.sqrt(np.log1p(cv_sq))
        log_mu = np.log(mu) - 0.5 * log_sigma ** 2

        # Per-row skewness based on player usage tier.
        if "season_avg_pts" in X.columns:
            tiers = self._assign_tier(X["season_avg_pts"].fillna(0).values)
            row_skew = np.array([
                max(self.tier_skewness.get(t, self.global_skewness), 0.0)
                for t in tiers
            ])
        else:
            row_skew = np.full(len(X), max(self.global_skewness, 0.0))

        skew_premium = row_skew * log_sigma / 6.0

        return np.maximum(np.exp(log_mu + self._z * log_sigma + skew_premium), 0.0)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_features = [f for f in feature_columns if f not in BOOL_FEATURES]
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    bool_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("bool", bool_transformer, [f for f in BOOL_FEATURES if f in feature_columns]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _subsample_for_runtime(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Cap train/val rows to keep full-history runs practical."""
    if len(X_train) > MAX_TRAIN_ROWS:
        orig = len(X_train)
        idx = X_train.sample(n=MAX_TRAIN_ROWS, random_state=42).index
        X_train = X_train.loc[idx]
        y_train = y_train.loc[idx]
        print(f"  Runtime cap: using {len(X_train):,}/{orig:,} training rows.")
    if len(X_val) > MAX_VAL_ROWS:
        idx = X_val.sample(n=MAX_VAL_ROWS, random_state=42).index
        X_val = X_val.loc[idx]
        y_val = y_val.loc[idx]
        print(f"  Runtime cap: using {len(X_val):,} validation rows.")
    return X_train, y_train, X_val, y_val


def _fit_pipeline(
    model_template: CatBoostRegressor,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sample_weight: pd.Series | None = None,
) -> Pipeline:
    """Fit a LightGBM pipeline with early stopping on the validation set."""
    pre = clone(preprocessor)
    estimator = clone(model_template)
    X_train_t = pre.fit_transform(X_train)
    X_val_t = pre.transform(X_val)
    estimator.fit(
        X_train_t, y_train,
        sample_weight=sample_weight,
        eval_set=[(X_val_t, y_val)],
    )
    return Pipeline(steps=[("preprocessor", pre), ("model", estimator)])


def _fit_quantile_ensemble(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    train_weights: np.ndarray | None = None,
) -> QuantileEnsemble:
    """Fit one CatBoost quantile pipeline per alpha and return the ensemble."""
    ensemble = QuantileEnsemble(alphas=QUANTILE_ALPHAS)

    for alpha in QUANTILE_ALPHAS:
        pre = clone(preprocessor)
        est = _make_quantile_model(alpha)

        X_train_t = pre.fit_transform(X_train)
        X_val_t = pre.transform(X_val)

        fit_kwargs: dict = {"eval_set": [(X_val_t, y_val)]}
        if train_weights is not None:
            fit_kwargs["sample_weight"] = train_weights

        est.fit(X_train_t, y_train, **fit_kwargs)

        ensemble.pipelines[alpha] = Pipeline(steps=[
            ("preprocessor", pre),
            ("model", est),
        ])
        best_iter = est.get_best_iteration() if hasattr(est, "get_best_iteration") else "N/A"
        print(f"  α={alpha:.2f}: best_iteration={best_iter}")

    return ensemble


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_all_models(datasets: dict[str, dict]) -> pd.DataFrame:
    """Train two-layer and quantile models, compare them, and save the best."""
    results: list[dict] = []
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for prop in PROPS:
        print(f"\n{'='*60}")
        print(f"Training for: {prop.upper()}")
        print(f"{'='*60}")

        data = datasets[prop]
        splits = split_dataset(data["X"], data["y"], data["meta"])
        X_train, y_train, _ = splits["train"]
        X_val, y_val, _ = splits["val"]
        X_test, y_test, _ = splits["test"]

        if X_train.empty or X_val.empty or X_test.empty:
            print(f"Skipping {prop}: one or more splits are empty.")
            continue

        feature_columns = data["feature_columns"]
        preprocessor = _build_preprocessor(feature_columns)

        X_train, y_train, X_val, y_val = _subsample_for_runtime(
            X_train, y_train, X_val, y_val
        )

        # =================================================================
        # Model A: Two-layer (mean + vol + log-normal skew adjustment)
        # =================================================================
        print("\n  [A] Two-Layer Model")
        print("  " + "─" * 40)

        print("  [A.1] Fitting mean model (RMSE)...")
        mean_pipeline = _fit_pipeline(
            MEAN_MODEL, preprocessor,
            X_train, y_train,
            X_val, y_val,
        )

        train_residuals = y_train.values - mean_pipeline.predict(X_train)
        global_skewness = float(compute_skew(train_residuals))

        # Per-tier skewness: stars have genuinely higher right-skew than
        # role players, so a single global value undershoots their upside.
        tier_skewness: dict[str, float] = {}
        if "season_avg_pts" in X_train.columns:
            tiers = TwoLayerPropModel._assign_tier(
                X_train["season_avg_pts"].fillna(0).values
            )
            for tier_name in TwoLayerPropModel.TIER_NAMES:
                mask = tiers == tier_name
                if mask.sum() >= 50:  # need enough samples
                    tier_skewness[tier_name] = float(
                        compute_skew(train_residuals[mask])
                    )
                else:
                    tier_skewness[tier_name] = global_skewness
            skew_str = ", ".join(
                f"{t}={tier_skewness[t]:.3f}" for t in TwoLayerPropModel.TIER_NAMES
            )
            print(f"  Skewness by tier: {skew_str}  (global={global_skewness:.3f})")
        else:
            for t in TwoLayerPropModel.TIER_NAMES:
                tier_skewness[t] = global_skewness
            print(f"  Skewness (global): {global_skewness:.3f}")

        vol_y_train = pd.Series(np.abs(train_residuals), index=X_train.index)
        vol_y_val = pd.Series(
            np.abs(y_val.values - mean_pipeline.predict(X_val)), index=X_val.index
        )

        print(f"  [A.2] Fitting vol model (MAE on |residuals|)...")
        vol_pipeline = _fit_pipeline(
            VOL_MODEL, preprocessor,
            X_train, vol_y_train,
            X_val, vol_y_val,
        )

        two_layer = TwoLayerPropModel(
            mean_pipeline, vol_pipeline, ALPHA, tier_skewness, global_skewness
        )
        tl_test_preds = two_layer.predict(X_test)
        tl_test_metrics = compute_metrics(y_test, tl_test_preds)
        tl_test_skew = compute_skew_metrics(y_test, tl_test_preds, ALPHA)

        # =================================================================
        # Model B: Direct quantile regression
        # =================================================================
        print(f"\n  [B] Quantile Model (alpha={ALPHA})")
        print("  " + "─" * 40)

        print(f"  [B.1] Fitting quantile model (Quantile:alpha={ALPHA})...")
        q_pipeline = _fit_pipeline(
            QUANTILE_MODEL, preprocessor,
            X_train, y_train,
            X_val, y_val,
        )

        quantile = QuantilePropModel(q_pipeline, ALPHA)
        q_test_preds = quantile.predict(X_test)
        q_test_metrics = compute_metrics(y_test, q_test_preds)
        q_test_skew = compute_skew_metrics(y_test, q_test_preds, ALPHA)

        # =================================================================
        # Head-to-head comparison
        # =================================================================
        print_comparison(
            prop,
            labels=["Two-Layer", "Quantile"],
            metrics_list=[tl_test_metrics, q_test_metrics],
            skew_list=[tl_test_skew, q_test_skew],
        )

        # =================================================================
        # Model C: Multi-Quantile Ensemble (primary artifact for inference)
        # =================================================================
        print(f"\n  [C] Multi-Quantile Ensemble ({len(QUANTILE_ALPHAS)} quantiles)")
        print("  " + "─" * 40)

        if "is_playoffs" in X_train.columns:
            train_weights = X_train["is_playoffs"].map({1: 16, 0: 1}).fillna(1).values
        else:
            train_weights = None

        ensemble = _fit_quantile_ensemble(
            preprocessor, X_train, y_train, X_val, y_val, train_weights
        )
        ens_test_preds = ensemble.predict_median(X_test)
        ens_test_metrics = compute_metrics(y_test, ens_test_preds)
        ens_test_skew = compute_skew_metrics(y_test, ens_test_preds, 0.50)

        print_comparison(
            prop,
            labels=["Two-Layer", "Q50 Ensemble"],
            metrics_list=[tl_test_metrics, ens_test_metrics],
            skew_list=[tl_test_skew, ens_test_skew],
        )

        print(f"\n  ★ Primary artifact: multi-quantile ensemble for {prop}")
        plot_test_predictions(y_test, ens_test_preds, prop, ens_test_metrics["mae"])

        for variant, preds, metrics, skew in [
            ("two-layer", tl_test_preds, tl_test_metrics, tl_test_skew),
            ("quantile-single", q_test_preds, q_test_metrics, q_test_skew),
            ("quantile-ensemble", ens_test_preds, ens_test_metrics, ens_test_skew),
        ]:
            results.append({
                "prop": prop,
                "model": variant,
                **{f"test_{k}": v for k, v in metrics.items()},
                **{f"test_{k}": v for k, v in skew.items()},
            })

        out_dir = MODELS_DIR / prop
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(ensemble, out_dir / "lightgbm.pkl")
        joblib.dump(two_layer, out_dir / "two_layer.pkl")
        joblib.dump(quantile, out_dir / "quantile.pkl")

        # Feature importances: mean split importance across all nine quantile pipelines.
        try:
            any_pre = next(iter(ensemble.pipelines.values())).named_steps["preprocessor"]
            transformed_features = list(any_pre.get_feature_names_out())
        except Exception:  # noqa: BLE001
            transformed_features = list(feature_columns)

        importances_list = []
        for _a, ens_pipeline in ensemble.pipelines.items():
            model_step = ens_pipeline.named_steps["model"]
            if hasattr(model_step, "feature_importances_"):
                importances_list.append(
                    pd.Series(model_step.feature_importances_, index=transformed_features)
                )
        if importances_list:
            mean_imp = (
                pd.concat(importances_list, axis=1)
                .mean(axis=1)
                .sort_values(ascending=False)
            )
            imp_df = mean_imp.reset_index()
            imp_df.columns = ["feature", "importance"]
            imp_df.to_csv(out_dir / "lightgbm_feature_importance.csv", index=False)

    return pd.DataFrame(results)
