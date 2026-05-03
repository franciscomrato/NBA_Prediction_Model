"""Rolling and season-to-date player feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import ROLLING_WINDOWS


def compute_rolling_features(game_logs: pd.DataFrame) -> pd.DataFrame:
    """
    Compute rolling mean/std and season-to-date averages per player-season.

    Expected input columns:
      - player_id, season, game_date
      - pts, reb, ast, min
    """
    df = game_logs.sort_values(["player_id", "season", "game_date"]).copy()
    stats = ["pts", "reb", "ast", "min"]

    grouped_game = df.groupby(["player_id", "season"], sort=False)
    df["season_game_number"] = grouped_game.cumcount() + 1
    df["games_played_this_season"] = grouped_game.cumcount()

    for stat in stats:
        grouped_stat = df.groupby(["player_id", "season"], sort=False)[stat]
        for window in ROLLING_WINDOWS:
            df[f"roll{window}_{stat}"] = grouped_stat.transform(
                lambda s: s.shift(1).rolling(window=window, min_periods=1).mean()
            )
            if window == 5:
                df[f"roll5_std_{stat}"] = grouped_stat.transform(
                    lambda s: s.shift(1).rolling(window=5, min_periods=2).std()
                )

        df[f"season_avg_{stat}"] = grouped_stat.transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )

    # Per-minute rate features — decouple production from minutes played.
    # A player who scores 25 in 30 min looks different from 25 in 40 min.
    rate_stats = ["pts", "reb", "ast"]
    shifted_min = df.groupby(["player_id", "season"], sort=False)["min"].transform(
        lambda s: s.shift(1)
    )
    for stat in rate_stats:
        shifted_stat = df.groupby(["player_id", "season"], sort=False)[stat].transform(
            lambda s: s.shift(1)
        )
        per_min = (shifted_stat / shifted_min).replace([np.inf, -np.inf], np.nan)
        df[f"roll5_{stat}_per_min"] = (
            per_min.groupby([df["player_id"], df["season"]], sort=False)
            .transform(lambda s: s.rolling(window=5, min_periods=1).mean())
        )

    return df
