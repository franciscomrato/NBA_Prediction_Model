"""Schedule and context-based feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _count_games_in_prior_days(dates: pd.Series, days: int = 7) -> pd.Series:
    """Count prior games within a rolling calendar window."""
    values = dates.astype("int64").to_numpy()
    window_ns = np.int64(days) * 24 * 60 * 60 * 1_000_000_000
    counts = np.zeros(len(values), dtype=np.int64)

    for i in range(len(values)):
        left = np.searchsorted(values, values[i] - window_ns, side="right")
        counts[i] = i - left
    return pd.Series(counts, index=dates.index)


def compute_rest_features(game_logs: pd.DataFrame) -> pd.DataFrame:
    """Add rest, home/away, and season progression context features."""
    df = game_logs.sort_values(["player_id", "season", "game_date"]).copy()
    df["game_date_dt"] = pd.to_datetime(df["game_date"])

    grouped = df.groupby(["player_id", "season"], sort=False)
    df["prev_game_date"] = grouped["game_date_dt"].shift(1)

    df["days_rest"] = (
        (df["game_date_dt"] - df["prev_game_date"]).dt.days.clip(upper=7).fillna(7).astype(int)
    )
    df["is_back_to_back"] = (df["days_rest"] == 1).astype(int)
    df["is_second_of_b2b"] = df["is_back_to_back"]
    df["is_home"] = (df["home_away"] == "H").astype(int)

    df["games_in_last_7_days"] = grouped["game_date_dt"].transform(
        _count_games_in_prior_days
    )

    season_start = df.groupby("season")["game_date_dt"].transform("min")
    df["days_into_season"] = (df["game_date_dt"] - season_start).dt.days.astype(int)

    # Playoff flag derived from the NBA game_id prefix (authoritative).
    # IDs are stored without leading zeros: 2xxxxxxx = regular season,
    # 4xxxxxxx = playoffs, 5xxxxxxx = play-in tournament.
    gid = df["game_id"].astype(str)
    df["is_playoffs"] = gid.str[0].isin(["4", "5"]).astype(int)

    # Playoff round (1-4) and series game number (1-7).
    # NBA playoff game_ids (as integers, leading zeros stripped) follow the
    # format 4SSRRMMG  (8 digits):
    #   SS = season,  RR = round (01-04),  MM = matchup,  G = game number.
    # Play-in (prefix '5') and regular-season games get 0 for both fields.
    is_playoff_game = gid.str[0] == "4"
    df["playoff_round"] = np.where(
        is_playoff_game & (gid.str.len() >= 5),
        gid.str[3:5].astype(float),
        0,
    ).astype(int)
    df["series_game_number"] = np.where(
        is_playoff_game & (gid.str.len() >= 8),
        gid.str[7].astype(float),
        0,
    ).astype(int)

    return df.drop(columns=["prev_game_date"])
