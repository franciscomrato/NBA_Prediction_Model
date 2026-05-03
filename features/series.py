"""Playoff series-scoped features.

Reconstructs series identity from the NBA game_id (format 4SSRRMMG: SS=season,
RR=round, MM=matchup within round, G=game number) and computes:

Player-level
  - prev_game_min_same_series      minutes in the previous game of THIS series
  - avg_min_in_current_series      running mean of player minutes in this series
  - min_last_playoff_game          most recent prior playoff game's minutes

Team-level
  - series_lead                    team_wins - team_losses entering this game
  - is_elimination_game            either side has 3 wins entering this game
  - prev_game_margin               team pts - opp pts in the previous series game

For non-playoff rows these features are set to NaN (numeric) or 0 (flags) so
the model can still train on the full season without leaking playoff context.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _add_series_key(df: pd.DataFrame) -> pd.DataFrame:
    gid = df["game_id"].astype(str).str.lstrip("0")
    is_po = gid.str[0] == "4"
    rnd = np.where(is_po & (gid.str.len() >= 5), gid.str[3:5], "00")
    matchup = np.where(is_po & (gid.str.len() >= 7), gid.str[5:7], "00")
    df["series_round_id"] = rnd
    df["series_matchup_id"] = matchup
    df["series_key"] = np.where(
        is_po,
        df["season"].astype(str) + "-" + pd.Series(rnd, index=df.index)
        + "-" + pd.Series(matchup, index=df.index),
        "",
    )
    return df


def compute_series_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append playoff-series features to a per-player-game DataFrame.

    Input must contain: game_id, season, game_date, player_id, team_id, min,
    pts, wl, is_playoffs.  All computations shift by 1 so rows only see prior
    information.
    """
    df = _add_series_key(df.copy())
    df["game_date_dt"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["player_id", "game_date_dt"]).reset_index(drop=True)

    is_po = df["is_playoffs"] == 1

    # ---------- player-level: within-series rolling minutes ----------
    po_grp = df[is_po].groupby(["player_id", "series_key"], sort=False)["min"]
    df["prev_game_min_same_series"] = np.nan
    df["avg_min_in_current_series"] = np.nan
    if len(po_grp):
        df.loc[is_po, "prev_game_min_same_series"] = po_grp.shift(1)
        df.loc[is_po, "avg_min_in_current_series"] = po_grp.transform(
            lambda s: s.shift(1).expanding(min_periods=1).mean()
        )

    # ---------- player-level: last playoff game minutes (any series) ----------
    # For every row (RS or PO), carry the most recent prior playoff-game min.
    po_min = df["min"].where(is_po)
    df["_po_min_shifted"] = (
        po_min.groupby(df["player_id"]).shift(1)
    )
    # Forward-fill per player so RS rows inherit the last playoff value.
    df["min_last_playoff_game"] = (
        df.groupby("player_id")["_po_min_shifted"].ffill()
    )
    df = df.drop(columns=["_po_min_shifted"])

    # ---------- team-level: series state ----------
    # One row per (game_id, team_id). Sum player pts to get team pts.
    team = (
        df.groupby(["game_id", "team_id"], as_index=False)
        .agg(
            game_date_dt=("game_date_dt", "first"),
            wl=("wl", "first"),
            series_key=("series_key", "first"),
            is_playoffs=("is_playoffs", "first"),
            team_pts=("pts", "sum"),
        )
    )
    game_total = team.groupby("game_id")["team_pts"].sum().rename("_game_total")
    team = team.merge(game_total, on="game_id")
    team["opp_pts"] = team["_game_total"] - team["team_pts"]
    team["margin"] = team["team_pts"] - team["opp_pts"]

    po_team = team[team["is_playoffs"] == 1].copy()
    po_team = po_team.sort_values(["team_id", "series_key", "game_date_dt"])
    g = po_team.groupby(["team_id", "series_key"], sort=False)
    po_team["team_wins_entering"] = g["wl"].transform(
        lambda s: (s.shift(1).eq("W")).cumsum()
    )
    po_team["team_losses_entering"] = g["wl"].transform(
        lambda s: (s.shift(1).eq("L")).cumsum()
    )
    po_team["prev_game_margin"] = g["margin"].shift(1)

    # Opponent wins via self-join on the same game_id.
    opp = po_team[["game_id", "team_id", "team_wins_entering"]].rename(
        columns={"team_id": "_opp_id", "team_wins_entering": "opp_wins_entering"}
    )
    joined = po_team.merge(opp, on="game_id")
    joined = joined[joined["team_id"] != joined["_opp_id"]]

    keep = joined[[
        "game_id", "team_id",
        "team_wins_entering", "team_losses_entering",
        "opp_wins_entering", "prev_game_margin",
    ]]
    df = df.merge(keep, on=["game_id", "team_id"], how="left")

    df["series_lead"] = (
        df["team_wins_entering"].fillna(0) - df["team_losses_entering"].fillna(0)
    )
    df["is_elimination_game"] = (
        (df["team_losses_entering"].fillna(0) == 3)
        | (df["opp_wins_entering"].fillna(0) == 3)
    ).astype(int)

    # Zero/NaN out non-playoff rows so RS training doesn't key off bogus values.
    non_po = df["is_playoffs"] != 1
    df.loc[non_po, ["prev_game_min_same_series", "avg_min_in_current_series",
                    "prev_game_margin"]] = np.nan
    df.loc[non_po, ["series_lead", "is_elimination_game"]] = 0

    df = df.drop(columns=["team_wins_entering", "team_losses_entering",
                          "opp_wins_entering", "game_date_dt"])
    return df.reset_index(drop=True)


def build_series_state_for_today(
    all_logs: pd.DataFrame,
    today_game: dict,
) -> dict:
    """Compute series-state features for a single future game not yet in logs.

    Parameters
    ----------
    all_logs : DataFrame of historical raw_game_logs for the current season.
        Must contain: game_id, season, game_date, team_id, wl, pts,
        and the playoff flag derivable from game_id prefix.
    today_game : dict with keys
        game_id, season, home_team_id, away_team_id.

    Returns {team_id: {prev_game_min_same_series: ..., ...}}-style lookup,
    but structured as nested dicts per side:
        {
            "home": {series_lead, is_elimination_game, prev_game_margin},
            "away": {series_lead, is_elimination_game, prev_game_margin},
            "series_key": "<season>-RR-MM",
        }
    For non-playoff game_ids returns zeros.
    """
    gid = str(today_game.get("game_id", "")).lstrip("0")
    if not gid or gid[0] != "4" or len(gid) < 8:
        return {
            "home": {"series_lead": 0, "is_elimination_game": 0,
                     "prev_game_margin": np.nan},
            "away": {"series_lead": 0, "is_elimination_game": 0,
                     "prev_game_margin": np.nan},
            "series_key": "",
        }
    rnd = gid[3:5]
    matchup = gid[5:7]
    # Derive season string from game_id ("4SS..." → "20SS-SS+1").
    ss = gid[1:3]
    season = f"20{ss}-{int(ss) + 1:02d}"
    key = f"{season}-{rnd}-{matchup}"

    # Find prior games in this series from all_logs.
    # At inference time all_logs may lack a 'season' column, so match only on
    # round and matchup — the logs are already scoped to the current season.
    logs = all_logs.copy()
    logs["_gid"] = logs["game_id"].astype(str).str.lstrip("0")
    base_mask = (
        (logs["_gid"].str[:1] == "4")
        & (logs["_gid"].str.len() >= 8)
        & (logs["_gid"].str[3:5] == rnd)
        & (logs["_gid"].str[5:7] == matchup)
    )
    if "season" in logs.columns:
        base_mask &= logs["season"].astype(str) == str(season)
    series_logs = logs[base_mask]

    if series_logs.empty:
        return {
            "home": {"series_lead": 0, "is_elimination_game": 0,
                     "prev_game_margin": np.nan},
            "away": {"series_lead": 0, "is_elimination_game": 0,
                     "prev_game_margin": np.nan},
            "series_key": key,
        }

    per_team_game = (
        series_logs.groupby(["game_id", "team_id"], as_index=False)
        .agg(game_date=("game_date", "first"), wl=("wl", "first"),
             team_pts=("pts", "sum"))
    )
    game_total = per_team_game.groupby("game_id")["team_pts"].sum().rename("_t")
    per_team_game = per_team_game.merge(game_total, on="game_id")
    per_team_game["margin"] = (
        per_team_game["team_pts"] - (per_team_game["_t"] - per_team_game["team_pts"])
    )
    per_team_game = per_team_game.sort_values("game_date")

    out = {"series_key": key}
    for side, tid in (("home", today_game["home_team_id"]),
                      ("away", today_game["away_team_id"])):
        mine = per_team_game[per_team_game["team_id"] == tid]
        wins = int((mine["wl"] == "W").sum())
        losses = int((mine["wl"] == "L").sum())
        opp = per_team_game[per_team_game["team_id"] != tid]
        opp_wins = int((opp["wl"] == "W").sum())
        prev_margin = (
            float(mine["margin"].iloc[-1]) if len(mine) else np.nan
        )
        out[side] = {
            "series_lead": wins - losses,
            "is_elimination_game": int(losses == 3 or opp_wins == 3),
            "prev_game_margin": prev_margin,
        }
    return out
