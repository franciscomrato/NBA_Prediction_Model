"""External projected minutes for today's predictions.

Sources (checked in priority order):
1. CSV file  — ``data/projected_minutes.csv`` with columns ``player`` and
   ``minutes``.  Populate this from any DFS site before running predictions.
2. RotoWire API — fetches projected minutes for tonight's games.  Free tier
   returns ~10 high-profile players; a subscription returns all players.
3. Season-average fallback — each player's own season-average minutes from
   the game logs already fetched by the pipeline.

The sources are *merged*: higher-priority sources override lower ones, but
players missing from the top source still get values from the fallback.

Usage from the CLI::

    # Option A: manually create the CSV (overrides everything)
    echo "player,minutes" > data/projected_minutes.csv
    echo "LeBron James,37.5" >> data/projected_minutes.csv

    # Option B: run without the CSV — RotoWire + season averages
    python -m today.cli
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJ_MIN_CSV = ROOT / "data" / "projected_minutes.csv"

_SUFFIX_RE = re.compile(r"\s+(?:jr|sr|ii|iii|iv)\.?$", re.IGNORECASE)

ROTOWIRE_URL = "https://www.rotowire.com/basketball/tables/minutes-today.php"


def _norm(name: str) -> str:
    """Normalize a player name: lowercase, strip periods and extra whitespace."""
    return re.sub(r"\.", "", name).lower().strip()


def load_projected_minutes_csv(
    path: Path | str | None = None,
) -> dict[str, float]:
    """Load projected minutes from a CSV file.

    Expected columns: ``player`` (or ``name``) and ``minutes`` (or ``min``).
    Returns {normalized_player_name: projected_minutes}, empty dict if the
    file doesn't exist or can't be parsed.
    """
    path = Path(path) if path else PROJ_MIN_CSV
    if not path.exists():
        return {}

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        print(f"  Warning: could not read {path}: {exc}")
        return {}

    # Flexible column matching.
    cols_lower = {c: c.lower().strip() for c in df.columns}
    name_col = min_col = None
    for orig, low in cols_lower.items():
        if low in ("player", "name", "player_name", "player name"):
            name_col = orig
        if low in ("minutes", "min", "mins", "proj_min", "projected_minutes"):
            min_col = orig

    if not name_col or not min_col:
        print(f"  Warning: {path} must have 'player' and 'minutes' columns.")
        return {}

    lookup: dict[str, float] = {}
    for _, row in df.iterrows():
        raw_name = str(row[name_col]).strip()
        if not raw_name or raw_name.lower() == "nan":
            continue
        try:
            mins = float(row[min_col])
        except (TypeError, ValueError):
            continue
        if mins <= 0:
            continue
        normed = _norm(raw_name)
        lookup[normed] = mins
        stripped = _SUFFIX_RE.sub("", normed).strip()
        if stripped != normed:
            lookup[stripped] = mins

    return lookup


def fetch_rotowire_minutes() -> dict[str, float]:
    """Fetch projected minutes from RotoWire's public API.

    Returns {normalized_player_name: projected_minutes}.
    Free tier returns ~10 players (typically the highest-profile starters);
    a RotoWire subscription returns the full slate.
    """
    try:
        req = Request(
            ROTOWIRE_URL,
            headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        )
        with urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except (URLError, json.JSONDecodeError, OSError) as exc:
        print(f"      RotoWire fetch failed: {exc}")
        return {}

    if not isinstance(data, list):
        return {}

    lookup: dict[str, float] = {}
    for player in data:
        name = player.get("name", "").strip()
        proj = player.get("proj")
        if not name or proj is None:
            continue
        try:
            mins = float(proj)
        except (TypeError, ValueError):
            continue
        if mins <= 0:
            continue
        normed = _norm(name)
        lookup[normed] = mins
        stripped = _SUFFIX_RE.sub("", normed).strip()
        if stripped != normed:
            lookup[stripped] = mins

    return lookup


def build_season_avg_minutes(all_logs: pd.DataFrame) -> dict[str, float]:
    """Compute each player's season-average minutes from game logs.

    This serves as the automatic fallback when no external CSV is provided.
    Returns {normalized_player_name: season_avg_minutes}.
    """
    if all_logs.empty or "min" not in all_logs.columns:
        return {}

    avgs = (
        all_logs.groupby("player_name")["min"]
        .mean()
        .to_dict()
    )
    return {_norm(name): float(mins) for name, mins in avgs.items() if mins > 0}


def get_projected_minutes(
    all_logs: pd.DataFrame | None = None,
    csv_path: Path | str | None = None,
) -> dict[str, float]:
    """Return the best available projected-minutes lookup.

    Sources are *merged* so that higher-priority data overrides lower:
    3. Season-average minutes from *all_logs*       (base layer)
    2. RotoWire projected minutes                   (overrides season avg)
    1. CSV file (``data/projected_minutes.csv``)    (highest priority)

    Returns {normalized_player_name: projected_minutes}.
    """
    # Start with season averages as the base layer.
    merged: dict[str, float] = {}
    if all_logs is not None and not all_logs.empty:
        avg_mins = build_season_avg_minutes(all_logs)
        if avg_mins:
            merged.update(avg_mins)
            print(f"      Season-average minutes for {len(avg_mins)} players (base).")

    # Layer on RotoWire projections (overrides season averages).
    rw_mins = fetch_rotowire_minutes()
    if rw_mins:
        merged.update(rw_mins)
        print(f"      RotoWire projected minutes for {len(rw_mins)} players (override).")

    # Layer on CSV (highest priority — overrides everything).
    csv_mins = load_projected_minutes_csv(csv_path)
    if csv_mins:
        merged.update(csv_mins)
        print(f"      CSV projected minutes for {len(csv_mins)} players (override).")

    if not merged:
        print("      No projected minutes available from any source.")

    return merged


def lookup_minutes(
    minutes_lookup: dict[str, float],
    player_name: str,
) -> float | None:
    """Look up a player's projected minutes.

    Tries exact normalized match first, then suffix-stripped fallback.
    Returns None if the player is not found.
    """
    key = _norm(player_name)
    mins = minutes_lookup.get(key)
    if mins is not None:
        return mins
    stripped = _SUFFIX_RE.sub("", key).strip()
    if stripped != key:
        return minutes_lookup.get(stripped)
    return None
