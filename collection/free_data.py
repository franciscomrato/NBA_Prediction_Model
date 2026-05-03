"""Load free CSV datasets and standardize them into raw game logs schema."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from collection.utils import parse_nba_minutes, split_matchup
from config import (
    FREE_DATA_ARCHIVE_PATH,
    FREE_DATA_DIR,
    FREE_DATA_GAMES_FILE,
    FREE_DATA_PLAYER_STATS_FILE,
)


TEAM_ID_TO_ABBR = {
    1610612737: "ATL",
    1610612738: "BOS",
    1610612739: "CLE",
    1610612740: "NOP",
    1610612741: "CHI",
    1610612742: "DAL",
    1610612743: "DEN",
    1610612744: "GSW",
    1610612745: "HOU",
    1610612746: "LAC",
    1610612747: "LAL",
    1610612748: "MIA",
    1610612749: "MIL",
    1610612750: "MIN",
    1610612751: "BKN",
    1610612752: "NYK",
    1610612753: "ORL",
    1610612754: "IND",
    1610612755: "PHI",
    1610612756: "PHX",
    1610612757: "POR",
    1610612758: "SAC",
    1610612759: "SAS",
    1610612760: "OKC",
    1610612761: "TOR",
    1610612762: "UTA",
    1610612763: "MEM",
    1610612764: "WAS",
    1610612765: "DET",
    1610612766: "CHA",
}


OUTPUT_COLUMNS = [
    "game_id",
    "game_date",
    "season",
    "player_id",
    "player_name",
    "team_id",
    "team_abbreviation",
    "opponent_team_abbr",
    "home_away",
    "min",
    "pts",
    "reb",
    "ast",
    "stl",
    "blk",
    "tov",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "plus_minus",
    "wl",
]


def _canon(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _canon_map(df: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    for col in df.columns:
        out.setdefault(_canon(col), col)
    return out


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cmap = _canon_map(df)
    for cand in candidates:
        key = _canon(cand)
        if key in cmap:
            return cmap[key]
    return None


def _series_or_nan(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    col = _pick_col(df, candidates)
    if col is None:
        return pd.Series(np.nan, index=df.index)
    return df[col]


def _find_csvs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.rglob("*.csv") if p.is_file()])


def _candidate_archives() -> list[Path]:
    candidates: list[Path] = []

    primary = Path(FREE_DATA_ARCHIVE_PATH).expanduser()
    if str(primary).strip():
        candidates.append(primary)

    downloads = Path.home() / "Downloads"
    common_names = [
        "archive.zip",
        "historical-nba-data-and-player-box-scores.zip",
    ]
    for name in common_names:
        path = downloads / name
        if path not in candidates:
            candidates.append(path)

    if downloads.exists():
        recent = sorted(
            downloads.glob("*.zip"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in recent[:5]:
            if path not in candidates:
                candidates.append(path)

    return candidates


def _extract_archive_if_needed() -> None:
    if _find_csvs(FREE_DATA_DIR):
        return

    for archive in _candidate_archives():
        if not archive.exists():
            continue
        try:
            print(f"No CSV files found in {FREE_DATA_DIR}. Extracting {archive} ...")
            shutil.unpack_archive(str(archive), str(FREE_DATA_DIR))
        except Exception as exc:  # noqa: BLE001
            print(f"  Failed to extract {archive}: {exc}")
            continue

        if _find_csvs(FREE_DATA_DIR):
            print(f"Extraction complete from {archive}.")
            return

    # If nothing extracted, _discover_files() will raise a clear error later.


def _paths_from_env(value: str | None) -> list[Path]:
    if not value:
        return []
    parts = [x.strip() for x in re.split(r"[;,]", value) if x.strip()]
    return [Path(p) for p in parts]


def _discover_files() -> tuple[list[Path], Path | None]:
    env_player_paths = _paths_from_env(FREE_DATA_PLAYER_STATS_FILE)
    if env_player_paths:
        missing = [str(p) for p in env_player_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing FREE_DATA_PLAYER_STATS_FILE paths: {missing}")
        games_path = Path(FREE_DATA_GAMES_FILE) if FREE_DATA_GAMES_FILE else None
        if games_path is not None and not games_path.exists():
            raise FileNotFoundError(f"FREE_DATA_GAMES_FILE not found: {games_path}")
        return env_player_paths, games_path

    _extract_archive_if_needed()
    csvs = _find_csvs(FREE_DATA_DIR)
    if not csvs:
        raise FileNotFoundError(
            f"No CSV files found under {FREE_DATA_DIR}. "
            "Place free source CSVs there, or set FREE_DATA_PLAYER_STATS_FILE."
        )

    preferred_player_names = {
        "playerstatistics.csv",
        "games_details.csv",
        "gamedetails.csv",
    }
    preferred_players = [p for p in csvs if p.name.lower() in preferred_player_names]
    if preferred_players:
        games_path = None
        for path in csvs:
            if _canon(path.stem) == "games":
                games_path = path
                break
        return sorted(preferred_players), games_path

    player_keywords = [
        "playerstatistics",
        "gamesdetails",
        "gamedetails",
        "boxscore",
        "boxscores",
        "playersbox",
        "regularseasonboxscores",
        "playerstats",
    ]
    player_exclude = [
        "advanced",
        "misc",
        "scoring",
        "usage",
        "fourfactors",
        "teamstatistics",
    ]
    games_keywords = ["games", "schedule"]

    player_paths: list[Path] = []
    games_path: Path | None = None

    for path in csvs:
        low = _canon(path.stem)
        if any(k in low for k in player_keywords) and not any(x in low for x in player_exclude):
            player_paths.append(path)

    if not player_paths:
        # Last-chance fallback for common Kaggle naming.
        for path in csvs:
            if path.name.lower() in {"playerstatistics.csv", "games_details.csv"}:
                player_paths.append(path)

    for path in csvs:
        low = _canon(path.stem)
        if any(k in low for k in games_keywords) and "detail" not in low and "player" not in low:
            games_path = path
            if path.name.lower() == "games.csv":
                break

    if not player_paths:
        names = ", ".join(p.name for p in csvs[:20])
        raise FileNotFoundError(
            "Could not locate player-level game stats CSV files. "
            "Expected names like PlayerStatistics.csv / games_details.csv / *box_scores*.csv. "
            f"Found: {names}"
        )

    return sorted(player_paths), games_path


def _load_csvs(paths: list[Path]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for path in paths:
        print(f"  Loading {path} ...")
        part = pd.read_csv(path, low_memory=False)
        part["__source_file"] = str(path)
        parts.append(part)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _load_games_df(games_path: Path | None) -> pd.DataFrame | None:
    if games_path is None:
        return None
    print(f"  Loading {games_path} ...")
    return pd.read_csv(games_path, low_memory=False)


def _coerce_season(value: object, game_date: object) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}", text):
            return text
        if re.fullmatch(r"\d{4}", text):
            year = int(text)
            return f"{year}-{(year + 1) % 100:02d}"
        if re.fullmatch(r"\d{5}", text) and text.startswith("2"):
            year = int(text[-4:])
            return f"{year}-{(year + 1) % 100:02d}"

    if isinstance(value, (int, float)) and not pd.isna(value):
        year = int(value)
        if 1990 <= year <= 2100:
            return f"{year}-{(year + 1) % 100:02d}"
        if 20000 <= year <= 29999:
            year = int(str(year)[-4:])
            return f"{year}-{(year + 1) % 100:02d}"

    dt = pd.to_datetime(game_date, errors="coerce")
    if pd.isna(dt):
        return None
    start_year = dt.year if dt.month >= 7 else dt.year - 1
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _coerce_season_series(season_raw: pd.Series, game_date: pd.Series) -> pd.Series:
    """Vectorized season normalization to avoid per-row datetime parsing overhead."""
    raw = season_raw.astype("string").str.strip()
    out = pd.Series(pd.NA, index=raw.index, dtype="string")

    mask_yyyy_yy = raw.str.fullmatch(r"\d{4}-\d{2}", na=False)
    out.loc[mask_yyyy_yy] = raw.loc[mask_yyyy_yy]

    mask_yyyy = raw.str.fullmatch(r"\d{4}", na=False) & out.isna()
    if mask_yyyy.any():
        years = raw.loc[mask_yyyy].astype(int)
        out.loc[mask_yyyy] = years.astype(str) + "-" + ((years + 1) % 100).astype(str).str.zfill(2)

    mask_season_id = raw.str.fullmatch(r"\d{5}", na=False) & raw.str.startswith("2", na=False) & out.isna()
    if mask_season_id.any():
        years = raw.loc[mask_season_id].str[-4:].astype(int)
        out.loc[mask_season_id] = years.astype(str) + "-" + ((years + 1) % 100).astype(str).str.zfill(2)

    dt = pd.to_datetime(game_date, errors="coerce")
    start_year = dt.dt.year.where(dt.dt.month >= 7, dt.dt.year - 1).astype("Int64")
    from_date = start_year.astype("string") + "-" + ((start_year + 1) % 100).astype("string").str.zfill(2)
    out = out.fillna(from_date)

    return out.where(out.notna(), None)


def _normalize_game_rows(player_df: pd.DataFrame, games_df: pd.DataFrame | None) -> pd.DataFrame:
    out = pd.DataFrame(index=player_df.index)

    game_id_col = _pick_col(player_df, ["game_id", "gameid", "id_game", "idgame"])
    if game_id_col is None:
        raise ValueError("Player stats CSV is missing a game_id column.")
    player_id_col = _pick_col(player_df, ["player_id", "playerid", "id_player", "idperson", "personid"])
    if player_id_col is None:
        raise ValueError("Player stats CSV is missing a player_id column.")
    team_id_col = _pick_col(player_df, ["team_id", "teamid", "id_team", "idteam"])

    player_name_col = _pick_col(player_df, ["player_name", "playername", "name"])
    first_name_col = _pick_col(player_df, ["first_name", "firstname"])
    last_name_col = _pick_col(player_df, ["last_name", "lastname"])

    out["game_id"] = player_df[game_id_col].astype(str).str.strip()
    out["player_id"] = pd.to_numeric(player_df[player_id_col], errors="coerce")
    if team_id_col is not None:
        out["team_id"] = pd.to_numeric(player_df[team_id_col], errors="coerce")
    else:
        out["team_id"] = np.nan

    if player_name_col is not None:
        out["player_name"] = player_df[player_name_col].astype(str).str.strip()
    elif first_name_col is not None and last_name_col is not None:
        out["player_name"] = (
            player_df[first_name_col].astype(str).str.strip()
            + " "
            + player_df[last_name_col].astype(str).str.strip()
        ).str.strip()
    else:
        raise ValueError("Player stats CSV is missing player name columns.")

    out["team_abbreviation"] = _series_or_nan(
        player_df,
        ["team_abbreviation", "teamabbr", "team_abbr", "team_tri_code"],
    ).astype("string")
    out["game_date"] = pd.to_datetime(
        _series_or_nan(
            player_df,
            [
                "game_date",
                "game_date_est",
                "game_datetime_est",
                "gamedatetimeest",
                "date",
            ],
        ),
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")
    out["season_raw"] = _series_or_nan(player_df, ["season", "season_id", "seasonid"])
    out["wl"] = _series_or_nan(player_df, ["wl"]).astype("string")
    out["matchup"] = _series_or_nan(player_df, ["matchup"]).astype("string")
    out["home_away"] = _series_or_nan(player_df, ["home_away", "homeaway"]).astype("string")
    out["home_flag"] = pd.to_numeric(_series_or_nan(player_df, ["home"]), errors="coerce")
    out["win_flag"] = pd.to_numeric(_series_or_nan(player_df, ["win"]), errors="coerce")

    minute_series = _series_or_nan(player_df, ["min", "minutes", "mp", "num_minutes", "numminutes"])
    out["min"] = minute_series.apply(parse_nba_minutes)

    numeric_map = {
        "pts": ["pts", "points"],
        "reb": ["reb", "rebounds"],
        "ast": ["ast", "assists"],
        "stl": ["stl", "steals"],
        "blk": ["blk", "blocks"],
        "tov": ["tov", "to", "turnovers"],
        "fgm": ["fgm", "field_goals_made"],
        "fga": ["fga", "field_goals_attempted"],
        "fg3m": ["fg3m", "fgm3", "three_point_field_goals_made"],
        "fg3a": ["fg3a", "fga3", "three_point_field_goals_attempted"],
        "ftm": ["ftm", "free_throws_made"],
        "fta": ["fta", "free_throws_attempted"],
        "plus_minus": ["plus_minus", "plusminus"],
    }
    numeric_map["reb"] = numeric_map["reb"] + ["reboundstotal"]
    numeric_map["ast"] = numeric_map["ast"] + ["assists"]
    numeric_map["stl"] = numeric_map["stl"] + ["steals"]
    numeric_map["blk"] = numeric_map["blk"] + ["blocks"]
    numeric_map["tov"] = numeric_map["tov"] + ["turnovers"]
    numeric_map["fga"] = numeric_map["fga"] + ["fieldgoalsattempted"]
    numeric_map["fgm"] = numeric_map["fgm"] + ["fieldgoalsmade"]
    numeric_map["fg3a"] = numeric_map["fg3a"] + ["threepointersattempted"]
    numeric_map["fg3m"] = numeric_map["fg3m"] + ["threepointersmade"]
    numeric_map["fta"] = numeric_map["fta"] + ["freethrowsattempted"]
    numeric_map["ftm"] = numeric_map["ftm"] + ["freethrowsmade"]
    numeric_map["plus_minus"] = numeric_map["plus_minus"] + ["plusminuspoints"]
    for out_col, aliases in numeric_map.items():
        out[out_col] = pd.to_numeric(_series_or_nan(player_df, aliases), errors="coerce")

    # Keep regular season, playoffs, and play-in games; drop preseason,
    # all-star, in-season tournaments, and other exhibition types.
    season_type = _series_or_nan(
        player_df,
        ["season_type", "season_type_all_star", "game_type", "gametype"],
    ).astype("string")
    competitive_mask = (
        season_type.isna()
        | season_type.str.contains("regular", case=False, na=False)
        | season_type.str.contains("playoff", case=False, na=False)
        | season_type.str.contains("play-in", case=False, na=False)
        | season_type.str.contains("playin", case=False, na=False)
    )
    out = out[competitive_mask].copy()

    if games_df is not None and not games_df.empty:
        gid_col = _pick_col(games_df, ["game_id", "gameid"])
        if gid_col is not None:
            gmap = pd.DataFrame()
            gmap["game_id"] = games_df[gid_col].astype(str).str.strip()
            gmap["home_team_id"] = pd.to_numeric(
                _series_or_nan(games_df, ["home_team_id", "hometeamid"]),
                errors="coerce",
            )
            gmap["away_team_id"] = pd.to_numeric(
                _series_or_nan(games_df, ["visitor_team_id", "away_team_id", "visitorteamid"]),
                errors="coerce",
            )
            gmap["home_team_wins"] = pd.to_numeric(
                _series_or_nan(games_df, ["home_team_wins", "hometeamwins"]),
                errors="coerce",
            )
            gmap["game_date_g"] = pd.to_datetime(
                _series_or_nan(
                    games_df,
                    [
                        "game_date",
                        "game_date_est",
                        "game_datetime_est",
                        "gamedatetimeest",
                        "date",
                    ],
                ),
                errors="coerce",
            ).dt.strftime("%Y-%m-%d")
            gmap["season_g"] = _series_or_nan(games_df, ["season", "season_id", "seasonid"])
            gmap = gmap.drop_duplicates(subset=["game_id"])

            out = out.merge(gmap, on="game_id", how="left")

            home_mask = out["team_id"] == out["home_team_id"]
            away_mask = out["team_id"] == out["away_team_id"]

            # If team_id was missing from player CSV, infer from game row + home flag.
            missing_team = out["team_id"].isna() & out["home_flag"].isin([0, 1])
            out.loc[missing_team & (out["home_flag"] == 1), "team_id"] = out["home_team_id"]
            out.loc[missing_team & (out["home_flag"] == 0), "team_id"] = out["away_team_id"]
            home_mask = out["team_id"] == out["home_team_id"]
            away_mask = out["team_id"] == out["away_team_id"]

            out["home_away"] = out["home_away"].where(out["home_away"].isin(["H", "A"]))
            out.loc[home_mask & out["home_away"].isna(), "home_away"] = "H"
            out.loc[away_mask & out["home_away"].isna(), "home_away"] = "A"

            out["opponent_team_id"] = np.where(
                home_mask,
                out["away_team_id"],
                np.where(away_mask, out["home_team_id"], np.nan),
            )

            team_win = np.where(
                home_mask,
                out["home_team_wins"],
                np.where(away_mask, 1 - out["home_team_wins"], np.nan),
            )
            out.loc[out["wl"].isna() & (team_win == 1), "wl"] = "W"
            out.loc[out["wl"].isna() & (team_win == 0), "wl"] = "L"
            out.loc[out["wl"].isna() & (out["win_flag"] == 1), "wl"] = "W"
            out.loc[out["wl"].isna() & (out["win_flag"] == 0), "wl"] = "L"

            out.loc[out["game_date"].isna(), "game_date"] = out["game_date_g"]
            out.loc[out["season_raw"].isna(), "season_raw"] = out["season_g"]

    # Fallback matchup parsing when available.
    if "matchup" in out.columns:
        parsed = out["matchup"].fillna("").apply(split_matchup)
        parsed_home = parsed.apply(lambda x: x[0] if isinstance(x, tuple) else None)
        parsed_opp = parsed.apply(lambda x: x[1] if isinstance(x, tuple) else None).astype("string")
        parsed_opp = parsed_opp.mask(parsed_opp.str.strip().eq(""), pd.NA)
        out["home_away"] = out["home_away"].where(out["home_away"].isin(["H", "A"]), parsed_home)
        out["opponent_team_abbr"] = out.get("opponent_team_abbr", pd.Series(np.nan, index=out.index))
        out["opponent_team_abbr"] = out["opponent_team_abbr"].fillna(parsed_opp)

    # Infer opponent team id from two-team game pair when still missing.
    pair_df = out[["game_id", "team_id"]].dropna().drop_duplicates()
    if not pair_df.empty:
        pairs = pair_df.merge(pair_df, on="game_id")
        pairs = pairs[pairs["team_id_x"] != pairs["team_id_y"]]
        pairs = pairs.drop_duplicates(subset=["game_id", "team_id_x"]).rename(
            columns={"team_id_x": "team_id", "team_id_y": "opponent_team_id_pair"}
        )
        out = out.merge(pairs[["game_id", "team_id", "opponent_team_id_pair"]], on=["game_id", "team_id"], how="left")
        if "opponent_team_id" not in out.columns:
            out["opponent_team_id"] = np.nan
        out["opponent_team_id"] = out["opponent_team_id"].fillna(out["opponent_team_id_pair"])
        out = out.drop(columns=["opponent_team_id_pair"], errors="ignore")

    # Team abbreviation map from source data + static fallback.
    team_abbr_map = dict(TEAM_ID_TO_ABBR)
    known = (
        out[["team_id", "team_abbreviation"]]
        .dropna()
        .drop_duplicates(subset=["team_id"])
        .astype({"team_id": int})
    )
    for _, row in known.iterrows():
        abbr = str(row["team_abbreviation"]).strip()
        if abbr:
            team_abbr_map[int(row["team_id"])] = abbr

    out["team_abbreviation"] = out["team_abbreviation"].fillna(out["team_id"].map(team_abbr_map))
    out["team_abbreviation"] = out["team_abbreviation"].fillna(out["team_id"].map(lambda x: f"T{int(x)}" if pd.notna(x) else np.nan))

    if "opponent_team_abbr" not in out.columns:
        out["opponent_team_abbr"] = np.nan
    out["opponent_team_abbr"] = out["opponent_team_abbr"].replace("", np.nan)
    out["opponent_team_abbr"] = out["opponent_team_abbr"].fillna(out["opponent_team_id"].map(team_abbr_map))

    # Last-resort defaults to keep schema complete.
    out["home_away"] = out["home_away"].where(out["home_away"].isin(["H", "A"]), "A")
    out["wl"] = out["wl"].astype("string").str.upper().str[0]
    out["wl"] = out["wl"].where(out["wl"].isin(["W", "L"]))
    out.loc[out["wl"].isna() & (out["win_flag"] == 1), "wl"] = "W"
    out.loc[out["wl"].isna() & (out["win_flag"] == 0), "wl"] = "L"
    out.loc[out["wl"].isna() & (out["plus_minus"] > 0), "wl"] = "W"
    out.loc[out["wl"].isna() & (out["plus_minus"] < 0), "wl"] = "L"

    # Season normalization and filtering happen after date fill.
    out["season"] = _coerce_season_series(out["season_raw"], out["game_date"])

    stats_cols = [
        "pts",
        "reb",
        "ast",
        "stl",
        "blk",
        "tov",
        "fgm",
        "fga",
        "fg3m",
        "fg3a",
        "ftm",
        "fta",
        "plus_minus",
    ]
    out["min"] = pd.to_numeric(out["min"], errors="coerce").fillna(0.0)
    for col in stats_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    out = out.dropna(
        subset=["game_id", "game_date", "season", "player_id", "player_name", "team_id"]
    ).copy()
    out["player_id"] = out["player_id"].astype(int)
    out["team_id"] = out["team_id"].astype(int)
    out["opponent_team_abbr"] = out["opponent_team_abbr"].fillna("")
    out = out.drop(columns=["home_flag", "win_flag"], errors="ignore")

    out = out.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return out


def load_free_raw_game_logs(seasons: list[str]) -> pd.DataFrame:
    """Read free CSV source files and return standardized raw game log rows."""
    chunks = list(iter_free_raw_game_logs(seasons=seasons))
    if not chunks:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    normalized = pd.concat(chunks, ignore_index=True)
    normalized = normalized.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
    normalized = normalized.drop_duplicates(subset=["game_id", "player_id"], keep="last")
    return normalized[OUTPUT_COLUMNS]


def iter_free_raw_game_logs(seasons: list[str], chunk_size: int = 200000) -> Iterator[pd.DataFrame]:
    """
    Stream free CSV source files in chunks and yield standardized raw game log rows.
    This keeps memory usage stable for large datasets.
    """
    player_paths, games_path = _discover_files()
    print(f"Found {len(player_paths)} player-stat CSV file(s).")
    games_df = _load_games_df(games_path)

    for path in player_paths:
        print(f"  Streaming {path} in chunks of {chunk_size:,} rows ...")
        reader = pd.read_csv(path, low_memory=False, chunksize=chunk_size)
        for chunk_idx, player_chunk in enumerate(reader, start=1):
            player_chunk["__source_file"] = str(path)
            normalized = _normalize_game_rows(player_chunk, games_df)
            if normalized.empty:
                continue
            normalized = normalized[normalized["season"].isin(seasons)].copy()
            if normalized.empty:
                continue
            print(
                f"    Prepared chunk {chunk_idx} from {path.name}: "
                f"{len(normalized):,} row(s)."
            )
            yield normalized[OUTPUT_COLUMNS]
