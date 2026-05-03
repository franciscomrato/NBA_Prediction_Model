"""Lineup and teammate availability features."""

from __future__ import annotations

import pandas as pd


def _build_player_pts_baseline(
    game_logs: pd.DataFrame,
    advanced_stats: pd.DataFrame,
) -> dict[tuple[int, str, int], float]:
    """
    Build team-season-player points baseline used for load-distribution features.
    Key: (team_id, season, player_id).
    """
    baseline: dict[tuple[int, str, int], float] = {}

    if not advanced_stats.empty:
        adv = advanced_stats[["player_id", "season", "team_id", "pts_per_game"]].dropna()
        for _, row in adv.iterrows():
            key = (int(row["team_id"]), row["season"], int(row["player_id"]))
            baseline[key] = float(row["pts_per_game"])

    # Fill missing baselines from in-season game-log averages.
    log_avg = (
        game_logs.groupby(["team_id", "season", "player_id"])["pts"]
        .mean()
        .reset_index(name="pts_avg")
    )
    for _, row in log_avg.iterrows():
        key = (int(row["team_id"]), row["season"], int(row["player_id"]))
        baseline.setdefault(key, float(row["pts_avg"]))

    return baseline


def compute_lineup_features(
    game_logs: pd.DataFrame,
    advanced_stats: pd.DataFrame,
    positions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Add lineup/availability features:
      - n_teammates_absent
      - star_absent
      - pg_absent
      - team_pts_pg_available
    """
    df = game_logs.copy()

    # Team-season roster (all players appearing at least once for that team-season).
    team_season_roster = (
        df.groupby(["team_id", "season"])["player_id"]
        .apply(lambda s: set(map(int, s.tolist())))
        .to_dict()
    )

    # Who actually played in each team-game.
    team_game_roster = (
        df.groupby(["game_id", "team_id", "season"])["player_id"]
        .apply(lambda s: set(map(int, s.tolist())))
        .to_dict()
    )

    # Precompute absences per team-game.
    absent_by_team_game: dict[tuple[str, int], set[int]] = {}
    for (game_id, team_id, season), present in team_game_roster.items():
        season_roster = team_season_roster.get((team_id, season), set())
        absent_by_team_game[(game_id, team_id)] = season_roster - present

    # Build player season averages for star / primary PG identification.
    season_player_avgs = (
        df.groupby(["team_id", "season", "player_id"])
        .agg(pts_avg=("pts", "mean"), ast_avg=("ast", "mean"))
        .reset_index()
    )

    position_map: dict[int, str | None] = {}
    if positions is not None and not positions.empty:
        position_map = (
            positions[["player_id", "position_group"]]
            .drop_duplicates("player_id")
            .set_index("player_id")["position_group"]
            .to_dict()
        )

    star_by_team_season: dict[tuple[int, str], int] = {}
    pg_by_team_season: dict[tuple[int, str], int] = {}
    grouped = season_player_avgs.groupby(["team_id", "season"])
    for (team_id, season), group in grouped:
        star_row = group.sort_values("pts_avg", ascending=False).iloc[0]
        star_by_team_season[(int(team_id), season)] = int(star_row["player_id"])

        guard_group = group[group["player_id"].map(lambda pid: position_map.get(int(pid)) == "Guard")]
        if guard_group.empty:
            guard_group = group
        pg_row = guard_group.sort_values("ast_avg", ascending=False).iloc[0]
        pg_by_team_season[(int(team_id), season)] = int(pg_row["player_id"])

    points_baseline = _build_player_pts_baseline(df, advanced_stats)

    n_absent_values: list[int] = []
    star_absent_values: list[int] = []
    pg_absent_values: list[int] = []
    available_pts_values: list[float] = []

    for _, row in df.iterrows():
        game_id = row["game_id"]
        team_id = int(row["team_id"])
        season = row["season"]
        player_id = int(row["player_id"])

        absent = absent_by_team_game.get((game_id, team_id), set())
        present = team_game_roster.get((game_id, team_id, season), set())

        star_id = star_by_team_season.get((team_id, season))
        pg_id = pg_by_team_season.get((team_id, season))

        n_absent_values.append(len(absent))
        star_absent_values.append(int(star_id in absent if star_id is not None else False))
        pg_absent_values.append(int(pg_id in absent if pg_id is not None else False))

        available_teammates = [pid for pid in present if pid != player_id]
        team_pts_available = sum(
            points_baseline.get((team_id, season, pid), 0.0) for pid in available_teammates
        )
        available_pts_values.append(float(team_pts_available))

    df["n_teammates_absent"] = n_absent_values
    df["star_absent"] = star_absent_values
    df["pg_absent"] = pg_absent_values
    df["team_pts_pg_available"] = available_pts_values

    return df
