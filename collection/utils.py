"""Shared helpers for collection scripts."""

from __future__ import annotations

import difflib
import logging
import random
import re
import sqlite3
import time
from datetime import datetime
from typing import Callable, Iterable, TypeVar

import pandas as pd


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a process-wide logger for collection scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def parse_nba_minutes(value: object) -> float | None:
    """Convert minute field representations into decimal minutes."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if ":" in text:
            minutes, seconds = text.split(":", 1)
            try:
                return int(minutes) + int(seconds) / 60.0
            except ValueError:
                return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def split_matchup(matchup: str) -> tuple[str, str]:
    """
    Parse MATCHUP strings like 'LAL vs. BOS' / 'LAL @ BOS'.
    Returns (home_away, opponent_abbr).
    """
    if not isinstance(matchup, str):
        return "A", ""
    matchup = matchup.strip()
    if "vs." in matchup:
        parts = matchup.split("vs.")
        return "H", parts[-1].strip()
    if "@" in matchup:
        parts = matchup.split("@")
        return "A", parts[-1].strip()
    return "A", ""


def normalise_name(name: str) -> str:
    """Normalize player names for matching across providers."""
    text = name.lower().strip()
    text = text.replace(".", "").replace("-", " ")
    text = text.replace("'", "")
    text = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def iso_date(value: object) -> str | None:
    """Convert a date-like object into YYYY-MM-DD text."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, str):
        return value[:10]
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    return str(value)[:10]


def fuzzy_lookup(
    lookup: dict[str, int],
    raw_name: str,
    cutoff: float = 0.9,
) -> int | None:
    """Find best matching player_id for a potentially noisy name."""
    normalized = normalise_name(raw_name)
    if normalized in lookup:
        return lookup[normalized]
    matches = difflib.get_close_matches(normalized, lookup.keys(), n=1, cutoff=cutoff)
    if not matches:
        return None
    return lookup[matches[0]]


def upsert_dataframe(
    conn: sqlite3.Connection,
    table: str,
    df: pd.DataFrame,
    columns: Iterable[str],
) -> int:
    """Insert or replace rows into sqlite table using explicit column order."""
    if df.empty:
        return 0
    col_list = list(columns)
    placeholders = ", ".join(["?"] * len(col_list))
    sql = f"""
        INSERT OR REPLACE INTO {table} ({", ".join(col_list)})
        VALUES ({placeholders})
    """
    batch_size = 50000
    inserted = 0

    # Keep None for missing values so sqlite stores NULLs, then upsert in batches.
    values = df[col_list].astype(object).where(pd.notna(df[col_list]), None)
    batch: list[tuple[object, ...]] = []
    for row in values.itertuples(index=False, name=None):
        batch.append(tuple(row))
        if len(batch) >= batch_size:
            conn.executemany(sql, batch)
            inserted += len(batch)
            batch.clear()

    if batch:
        conn.executemany(sql, batch)
        inserted += len(batch)

    conn.commit()
    return inserted


def call_with_retries(
    fn: Callable[[], T],
    *,
    attempts: int,
    base_sleep: float,
    backoff: float = 1.8,
    max_sleep: float = 90.0,
    context: str = "NBA API request",
) -> T:
    """Run a callable with retry + exponential backoff for transient failures."""
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            if attempt >= attempts:
                raise
            sleep_for = min(max_sleep, base_sleep * (backoff ** (attempt - 1)))
            sleep_for += random.uniform(0.0, 0.8)
            LOGGER.warning(
                "%s failed (%d/%d): %s. Retrying in %.1fs...",
                context,
                attempt,
                attempts,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)

    raise RuntimeError(f"{context} failed unexpectedly after retries.")
