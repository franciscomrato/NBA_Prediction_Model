"""Opponent matchup features including DvP, pace, and defensive context."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _season_to_prior(season: str) -> str | None:
    try:
        start, end = season.split("-")
        prior_start = int(start) - 1
        prior_end = int(start[-2:])  # e.g. 2021-22 -> 20-21
        return f"{prior_start}-{prior_end:02d}"
    except Exception:  # noqa: BLE001
        return None


def _ensure_opponent_team_id(df: pd.DataFrame, team_stats: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "opp_team_id" in out.columns:
        return out

    team_lookup = (
        team_stats[["team_id", "team_abbreviation", "season"]]
        .drop_duplicates()
        .rename(columns={"team_abbreviation": "opponent_team_abbr", "team_id": "opp_team_id"})
    )
    out = out.merge(team_lookup, on=["opponent_team_abbr", "season"], how="left")

    fallback = (
        team_stats[["team_id", "team_abbreviation"]]
        .drop_duplicates("team_abbreviation")
        .rename(columns={"team_abbreviation": "opponent_team_abbr", "team_id": "opp_team_id_fallback"})
    )
    out = out.merge(fallback, on="opponent_team_abbr", how="left")
    out["opp_team_id"] = out["opp_team_id"].fillna(out["opp_team_id_fallback"])
    out["opp_team_id"] = pd.to_numeric(out["opp_team_id"], errors="coerce")
    out = out.drop(columns=["opp_team_id_fallback"])
    return out


def compute_matchup_features(
    game_logs: pd.DataFrame,
    team_stats: pd.DataFrame,
    positions: pd.DataFrame,
    game_totals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Attach opponent season context and game total features."""
    df = _ensure_opponent_team_id(game_logs, team_stats)

    if "position_group" not in df.columns:
        df = df.merge(
            positions[["player_id", "position_group"]],
            on="player_id",
            how="left",
        )

    base = team_stats[["team_id", "season", "pace", "def_rating", "pts_allowed_per_game"]].copy()
    base = base.rename(columns={"team_id": "opp_team_id"})

    current = base.rename(
        columns={
            "pace": "opp_pace_current",
            "def_rating": "opp_def_rating_current",
            "pts_allowed_per_game": "opp_pts_allowed_pg_current",
        }
    )
    df = df.merge(current, on=["opp_team_id", "season"], how="left")

    df["prior_season"] = df["season"].map(_season_to_prior)
    prior = base.rename(
        columns={
            "season": "prior_season",
            "pace": "opp_pace_prior",
            "def_rating": "opp_def_rating_prior",
            "pts_allowed_per_game": "opp_pts_allowed_pg_prior",
        }
    )
    df = df.merge(prior, on=["opp_team_id", "prior_season"], how="left")

    df["opp_pace"] = df["opp_pace_current"].fillna(df["opp_pace_prior"])
    df["opp_def_rating"] = df["opp_def_rating_current"].fillna(df["opp_def_rating_prior"])
    df["opp_pts_allowed_pg"] = df["opp_pts_allowed_pg_current"].fillna(
        df["opp_pts_allowed_pg_prior"]
    )
    df["used_prior_season_team_stats"] = (
        df["opp_pace_current"].isna() & df["opp_pace_prior"].notna()
    ).astype(int)

    if game_totals is not None and not game_totals.empty:
        df = df.merge(game_totals[["game_id", "game_total_line"]], on="game_id", how="left")

    drop_cols = [
        "opp_pace_current",
        "opp_def_rating_current",
        "opp_pts_allowed_pg_current",
        "opp_pace_prior",
        "opp_def_rating_prior",
        "opp_pts_allowed_pg_prior",
    ]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])


def compute_dvp(game_logs: pd.DataFrame, player_positions: pd.DataFrame) -> pd.DataFrame:
    """
    Compute no-leakage DvP features:
      - dvp_pts, dvp_reb, dvp_ast
      - dvp_n_games
    """
    df = game_logs.copy()
    if "position_group" not in df.columns:
        df = df.merge(
            player_positions[["player_id", "position_group"]],
            on="player_id",
            how="left",
        )
    if "opp_team_id" not in df.columns:
        raise ValueError("compute_dvp requires `opp_team_id` in input dataframe.")

    base = df[
        ["game_id", "player_id", "game_date", "opp_team_id", "position_group", "pts", "reb", "ast"]
    ].copy()
    base = base.dropna(subset=["opp_team_id", "position_group"])
    base["game_date"] = pd.to_datetime(base["game_date"])
    base["opp_team_id"] = pd.to_numeric(base["opp_team_id"], errors="coerce").astype("Int64")
    base = base.dropna(subset=["opp_team_id"])
    base["opp_team_id"] = base["opp_team_id"].astype(int)

    # Aggregate to game-level by defending team + position to avoid same-game leakage.
    allowed = (
        base.groupby(["opp_team_id", "position_group", "game_id", "game_date"], as_index=False)[
            ["pts", "reb", "ast"]
        ]
        .mean()
        .sort_values(["opp_team_id", "position_group", "game_date", "game_id"])
    )

    group_keys = ["opp_team_id", "position_group"]
    grouped = allowed.groupby(group_keys, sort=False)
    allowed["dvp_n_games"] = grouped.cumcount()

    for stat in ["pts", "reb", "ast"]:
        cumulative = grouped[stat].cumsum() - allowed[stat]
        prior_n = allowed["dvp_n_games"].replace(0, np.nan)
        allowed[f"dvp_{stat}"] = cumulative / prior_n

    merged = base.merge(
        allowed[
            ["opp_team_id", "position_group", "game_id", "dvp_pts", "dvp_reb", "dvp_ast", "dvp_n_games"]
        ],
        on=["opp_team_id", "position_group", "game_id"],
        how="left",
    )

    return merged[["game_id", "player_id", "dvp_pts", "dvp_reb", "dvp_ast", "dvp_n_games"]]
