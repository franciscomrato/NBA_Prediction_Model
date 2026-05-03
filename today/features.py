"""Build the model feature vector for each player in today's games."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from features.series import build_series_state_for_today

# The exact feature list the trained models expect (from features/assemble.py)
COMMON_FEATURES = [
    "roll5_pts", "roll10_pts", "roll20_pts", "season_avg_pts",
    "roll5_reb", "roll10_reb", "roll20_reb", "season_avg_reb",
    "roll5_ast", "roll10_ast", "roll20_ast", "season_avg_ast",
    "roll5_min", "roll10_min", "roll20_min", "season_avg_min",
    "roll5_std_pts", "roll5_std_reb", "roll5_std_ast", "roll5_std_min",
    "dvp_pts", "dvp_reb", "dvp_ast", "dvp_n_games",
    "opp_pace", "opp_def_rating", "opp_pts_allowed_pg",
    "days_rest", "is_home",
    "games_played_this_season", "days_into_season",
    "n_teammates_absent", "star_absent", "pg_absent", "team_pts_pg_available",
    "prior_usg_pct", "prior_ts_pct", "prior_ast_pct", "prior_reb_pct", "prior_min_per_game",
    "games_in_last_7_days",
    "is_playoffs",
    "pred_min",
    "roll5_pts_per_min",
    "roll5_reb_per_min",
    "roll5_ast_per_min",
]

_STATS = ["pts", "reb", "ast", "min"]
_WINDOWS = [5, 10, 20]


# ---------------------------------------------------------------------------
# Per-player stat builders
# ---------------------------------------------------------------------------

def _rolling_stats(logs: pd.DataFrame) -> dict[str, float | None]:
    """Compute rolling averages, season averages, 5-game stdev, and per-minute rates."""
    out: dict[str, float | None] = {}
    for stat in _STATS:
        vals = logs[stat].astype(float).dropna().values
        n = len(vals)
        for w in _WINDOWS:
            window = vals[-w:] if n >= 1 else np.array([])
            out[f"roll{w}_{stat}"] = float(window.mean()) if len(window) > 0 else None
        out[f"season_avg_{stat}"] = float(vals.mean()) if n > 0 else None
        recent5 = vals[-5:] if n >= 2 else vals
        out[f"roll5_std_{stat}"] = float(recent5.std(ddof=1)) if len(recent5) >= 2 else 0.0

    # Per-minute rate features (last 5 games)
    min_vals = logs["min"].astype(float).dropna().values
    for stat in ["pts", "reb", "ast"]:
        stat_vals = logs[stat].astype(float).dropna().values
        n = min(len(stat_vals), len(min_vals))
        if n >= 1:
            recent_stat = stat_vals[-5:] if n >= 1 else stat_vals
            recent_min = min_vals[-5:] if n >= 1 else min_vals
            # Compute per-game rates then average (matches training logic)
            rates = recent_stat / np.where(recent_min > 0, recent_min, np.nan)
            valid_rates = rates[~np.isnan(rates)]
            out[f"roll5_{stat}_per_min"] = float(valid_rates.mean()) if len(valid_rates) > 0 else None
        else:
            out[f"roll5_{stat}_per_min"] = None
    return out


def _player_series_features(
    player_logs: pd.DataFrame,
    current_series_key: str,
) -> dict[str, float | None]:
    """Player-level series recency (prev/avg minutes in THIS series; last playoff game min)."""
    out = {
        "prev_game_min_same_series": None,
        "avg_min_in_current_series": None,
        "min_last_playoff_game": None,
    }
    if player_logs.empty:
        return out

    logs = player_logs.copy()
    gid = logs["game_id"].astype(str).str.lstrip("0")
    is_po = gid.str[0] == "4"
    po_logs = logs[is_po].sort_values("game_date")

    if not po_logs.empty:
        out["min_last_playoff_game"] = float(po_logs["min"].iloc[-1])

    if current_series_key and not po_logs.empty:
        po_gid = po_logs["game_id"].astype(str).str.lstrip("0")
        # Reconstruct series_key from game_id digits alone: "<season>-RR-MM".
        # Format 4SSRRMMG: SS at [1:3], RR at [3:5], MM at [5:7].
        ss = po_gid.str[1:3]
        season_str = "20" + ss + "-" + (ss.astype(int) + 1).apply(lambda x: f"{x:02d}")
        rnd = po_gid.str[3:5]
        mm = po_gid.str[5:7]
        ser_key = season_str + "-" + rnd + "-" + mm
        same = po_logs[ser_key.values == current_series_key]
        if not same.empty:
            mins = same["min"].astype(float).values
            out["prev_game_min_same_series"] = float(mins[-1])
            out["avg_min_in_current_series"] = float(mins.mean())

    return out


def _context_features(logs: pd.DataFrame, today: date) -> dict[str, Any]:
    """Rest days, back-to-back, schedule load."""
    if logs.empty:
        return {
            "days_rest": 7,
            "is_back_to_back": 0,
            "games_played_this_season": 0,
            "days_into_season": 0,
            "games_in_last_7_days": 0,
        }
    dates = pd.to_datetime(logs["game_date"]).dt.date
    last = dates.max()
    days_rest = (today - last).days
    cutoff = today - timedelta(days=7)
    return {
        "days_rest": min(int(days_rest), 7),
        "is_back_to_back": int(days_rest == 1),
        "games_played_this_season": len(logs),
        "days_into_season": (today - dates.min()).days,
        "games_in_last_7_days": int((dates >= cutoff).sum()),
    }


def _dvp_features(
    all_logs: pd.DataFrame,
    positions: pd.DataFrame,
    opp_team_abbr: str,
    position_group: str | None,
) -> dict[str, Any]:
    """
    Defense-vs-position: average pts/reb/ast the opponent has allowed
    this season to players in the same position group.
    """
    null = {"dvp_pts": None, "dvp_reb": None, "dvp_ast": None, "dvp_n_games": 0}
    if all_logs.empty or position_group is None or "matchup" not in all_logs.columns:
        return null

    # Attach position to logs
    logs_pos = all_logs.merge(
        positions[["player_id", "position_group"]], on="player_id", how="left"
    )
    logs_pos = logs_pos[logs_pos["position_group"] == position_group]

    # Parse matchup to find the opponent abbreviation for each row.
    # Format: "LAL vs. BOS" (home game, opponent = BOS)
    #         "LAL @ BOS"   (away game, opponent = BOS)
    def _parse_opp(matchup: str) -> str:
        if "vs." in matchup:
            return matchup.split("vs.")[-1].strip()
        if "@" in matchup:
            return matchup.split("@")[-1].strip()
        return ""

    logs_pos = logs_pos.copy()
    logs_pos["_opp"] = logs_pos["matchup"].apply(_parse_opp)
    facing = logs_pos[logs_pos["_opp"] == opp_team_abbr]

    n = len(facing)
    if n == 0:
        return null
    return {
        "dvp_pts": float(facing["pts"].mean()),
        "dvp_reb": float(facing["reb"].mean()),
        "dvp_ast": float(facing["ast"].mean()),
        "dvp_n_games": n,
    }


def _lineup_features(
    player_id: int,
    roster_ids: list[int],
    season_roster_ids: list[int],
    player_season_stats: pd.DataFrame,
    positions: pd.DataFrame,
) -> dict[str, Any]:
    """Teammate absence and available scoring load."""
    absent_ids = set(season_roster_ids) - set(roster_ids)

    pts_lookup: dict[int, float] = {
        int(r["player_id"]): float(r.get("pts") or 0)
        for _, r in player_season_stats.iterrows()
    }
    ast_lookup: dict[int, float] = {
        int(r["player_id"]): float(r.get("ast") or 0)
        for _, r in player_season_stats.iterrows()
    }

    # Star = highest scoring player on season roster
    team_pts = {pid: pts_lookup.get(pid, 0.0) for pid in season_roster_ids}
    star_id = max(team_pts, key=team_pts.get) if team_pts else None

    # Primary guard = guard with most assists; fallback to any player
    pos_map: dict[int, str] = {}
    if not positions.empty:
        pos_map = positions.set_index("player_id")["position_group"].to_dict()
    guards = [pid for pid in season_roster_ids if pos_map.get(pid) == "Guard"]
    pool = guards if guards else season_roster_ids
    pg_id = max(pool, key=lambda pid: ast_lookup.get(pid, 0.0)) if pool else None

    available_teammates = [pid for pid in roster_ids if pid != player_id]
    team_pts_available = sum(pts_lookup.get(pid, 0.0) for pid in available_teammates)

    return {
        "n_teammates_absent": len(absent_ids),
        "star_absent": int(star_id in absent_ids) if star_id is not None else 0,
        "pg_absent": int(pg_id in absent_ids) if pg_id is not None else 0,
        "team_pts_pg_available": float(team_pts_available),
    }


# ---------------------------------------------------------------------------
# Main assembly function
# ---------------------------------------------------------------------------

def build_features_for_game(
    game: dict[str, Any],
    all_logs: pd.DataFrame,
    team_stats: pd.DataFrame,
    player_season_stats: pd.DataFrame,
    prior_season_stats: pd.DataFrame,
    positions: pd.DataFrame,
    home_roster_ids: list[int],
    away_roster_ids: list[int],
    today: date | None = None,
    minutes_model=None,
    dff_minutes: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Build one feature row per player in a game.

    Parameters
    ----------
    dff_minutes : dict, optional
        External projected minutes from Daily Fantasy Fuel.
        Keyed by normalized player name.  When provided, these are used
        for the ``pred_min`` feature instead of the internal minutes model.
    minutes_model : optional
        Legacy minutes sub-model.  Ignored when *dff_minutes* is provided.

    Returns a DataFrame with:
      player_id, player_name, team_abbr, team_side, plus all COMMON_FEATURES columns.
    Rows for players with no season game-log data are skipped.
    """
    if today is None:
        today = date.today()

    # Derive playoff flag from the game_id prefix (same logic as training data).
    # IDs without leading zeros: 4xxxxxxx = playoffs, 5xxxxxxx = play-in.
    game_id_str = str(game.get("game_id", "")).lstrip("0")
    is_playoffs_game = int(game_id_str[:1] in ["4", "5"]) if game_id_str else 0

    # Playoff round (1-4) and series game number (1-7).
    # Format 4SSRRMMG: RR = round at [3:5], G = game number at [7].
    is_playoff_id = game_id_str[:1] == "4"
    playoff_round = int(game_id_str[3:5]) if is_playoff_id and len(game_id_str) >= 5 else 0
    series_game_number = int(game_id_str[7]) if is_playoff_id and len(game_id_str) >= 8 else 0

    # Team-level series state (wins-losses, elimination flag, prev margin) for
    # this specific matchup, reconstructed from prior games in all_logs.
    series_state = build_series_state_for_today(all_logs, game)
    current_series_key = series_state.get("series_key", "")

    rows: list[dict[str, Any]] = []

    for side in ("home", "away"):
        team_id = game[f"{side}_team_id"]
        team_abbr = game[f"{side}_team_abbr"]
        opp_side = "away" if side == "home" else "home"
        opp_abbr = game[f"{opp_side}_team_abbr"]
        is_home = int(side == "home")
        roster_ids = home_roster_ids if side == "home" else away_roster_ids

        # Opponent defensive context
        opp_row = team_stats[team_stats["team_abbreviation"] == opp_abbr]

        def _safe(col: str) -> float | None:
            if opp_row.empty or col not in opp_row.columns:
                return None
            val = opp_row[col].iloc[0]
            return float(val) if pd.notna(val) else None

        opp_pace = _safe("pace")
        opp_def_rating = _safe("def_rating")
        opp_pts_allowed = _safe("pts_allowed_per_game")

        # Season roster = everyone who appeared at least once for this team
        team_logs = all_logs[all_logs["team_id"] == team_id]
        season_roster_ids = team_logs["player_id"].astype(int).unique().tolist()

        for player_id in roster_ids:
            player_logs = (
                team_logs[team_logs["player_id"] == player_id]
                .sort_values("game_date")
            )
            # Only games played before today (no future leakage)
            player_logs = player_logs[player_logs["game_date"] < today.isoformat()]

            if player_logs.empty:
                continue  # No data this season → skip

            player_name = (
                player_logs["player_name"].iloc[-1]
                if "player_name" in player_logs.columns
                else str(player_id)
            )

            # Position
            pos_row = positions[positions["player_id"] == player_id]
            position_group = pos_row["position_group"].iloc[0] if not pos_row.empty else None

            rolling = _rolling_stats(player_logs)
            context = _context_features(player_logs, today)
            series = _player_series_features(player_logs, current_series_key)
            team_series = series_state.get(side, {})
            dvp = _dvp_features(all_logs, positions, opp_abbr, position_group)
            lineup = _lineup_features(
                player_id, roster_ids, season_roster_ids,
                player_season_stats, positions,
            )

            # Prior season advanced stats
            prior_row = prior_season_stats[prior_season_stats["player_id"] == player_id]
            if not prior_row.empty:
                p = prior_row.iloc[0]
                prior_usg = float(p.get("usg_pct") or 0) or None
                prior_ts = float(p.get("ts_pct") or 0) or None
                prior_ast = float(p.get("ast_pct") or 0) or None
                prior_reb = float(p.get("reb_pct") or 0) or None
                prior_min = float(p.get("min") or 0) or None
                is_first = 0
            else:
                prior_usg = prior_ts = prior_ast = prior_reb = prior_min = None
                is_first = 1

            row: dict[str, Any] = {
                # Metadata (not features)
                "player_id": player_id,
                "player_name": player_name,
                "team_abbr": team_abbr,
                "team_side": side,
                # Context
                "is_home": is_home,
                "is_playoffs": is_playoffs_game,
                "playoff_round": playoff_round,
                "series_game_number": series_game_number,
                "opp_pace": opp_pace,
                "opp_def_rating": opp_def_rating,
                "opp_pts_allowed_pg": opp_pts_allowed,
                # Prior season
                "prior_usg_pct": prior_usg,
                "prior_ts_pct": prior_ts,
                "prior_ast_pct": prior_ast,
                "prior_reb_pct": prior_reb,
                "prior_min_per_game": prior_min,
                "is_first_season": is_first,
                # Team series state
                "series_lead": team_series.get("series_lead", 0),
                "is_elimination_game": team_series.get("is_elimination_game", 0),
                "prev_game_margin": team_series.get("prev_game_margin"),
                **rolling,
                **context,
                **series,
                **dvp,
                **lineup,
            }
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Populate pred_min — prefer external DFF projections over internal model.
    if dff_minutes:
        from today.dff import lookup_minutes

        df["pred_min"] = df["player_name"].apply(
            lambda n: lookup_minutes(dff_minutes, n)
        )
        matched = df["pred_min"].notna().sum()
        print(f"  DFF minutes matched: {matched}/{len(df)} players")

        # Fall back to minutes model for any unmatched players.
        unmatched = df["pred_min"].isna()
        if unmatched.any() and minutes_model is not None:
            from models.train_minutes import MINUTES_FEATURES as _MIN_FEATS
            X_min = df.loc[unmatched].reindex(columns=_MIN_FEATS)
            try:
                df.loc[unmatched, "pred_min"] = minutes_model.predict(X_min).clip(0, 48)
            except Exception:
                pass
    elif minutes_model is not None:
        from models.train_minutes import MINUTES_FEATURES as _MIN_FEATS
        X_min = df.reindex(columns=_MIN_FEATS)
        try:
            preds = minutes_model.predict(X_min).clip(0, 48)
            df["pred_min"] = preds
        except Exception as exc:
            print(f"  Warning: minutes model prediction failed: {exc}")
            df["pred_min"] = None
    else:
        df["pred_min"] = None

    # Ensure all COMMON_FEATURES columns exist (fill missing with NaN)
    for col in COMMON_FEATURES:
        if col not in df.columns:
            df[col] = None

    return df
