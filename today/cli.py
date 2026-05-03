"""
NBA Prop Predictor — today's games CLI.

Usage:
    python -m today.cli [OPTIONS]
    python today/cli.py [OPTIONS]

Options:
    --min-edge FLOAT       Edge threshold for display (default: 0.03)
    --max-bets INT         Max rows per table (default: 15)
    --stat STAT            Filter to one stat: points | rebounds | assists
    --no-deep-dive         Skip the interactive alt-line deep-dive step
    --max-deep-games INT   Hard cap on deep dives per session (default: 3)
    --bankroll FLOAT       Bankroll for Kelly stake sizing display (default: 1000)
    --kelly-fraction FLOAT Fractional Kelly multiplier (default: 0.25)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

from today.fetch import (
    current_season,
    prior_season,
    get_todays_games,
    get_season_game_logs,
    get_team_stats,
    derive_team_stats_from_logs,
    compute_pts_allowed,
    get_player_season_stats,
    get_team_roster,
    get_positions_from_db,
)
from today.features import build_features_for_game
from today.predict import load_models, load_calibration_maps, predict, predict_quantiles, QuantilePrediction
from today.dff import get_projected_minutes
from today.odds import get_todays_props, get_todays_events, fetch_standard_lines_all_games, fetch_alt_lines_for_game
from today.ev import rank_opportunities, dedupe_by_player, BetOpportunity, MarketOffer
from today.budget import TheOddsApiBudget, check_budget, estimate_call_cost, BudgetExhaustedError


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NBA Prop Predictor — EV-ranked opportunities from DraftKings"
    )
    p.add_argument("--min-edge", type=float, default=0.03,
                   metavar="FLOAT", help="Edge threshold (default: 0.03)")
    p.add_argument("--max-bets", type=int, default=15,
                   metavar="INT", help="Max rows per table (default: 15)")
    p.add_argument("--stat", choices=["points", "rebounds", "assists"], default=None,
                   help="Filter to one stat")
    p.add_argument("--no-deep-dive", action="store_true",
                   help="Skip the interactive alt-line deep-dive step")
    p.add_argument("--max-deep-games", type=int, default=3,
                   metavar="INT", help="Hard cap on deep dives per session (default: 3)")
    p.add_argument("--bankroll", type=float, default=1000.0,
                   metavar="FLOAT", help="Bankroll for stake sizing display (default: 1000)")
    p.add_argument("--kelly-fraction", type=float, default=0.25,
                   metavar="FLOAT", help="Fractional Kelly multiplier (default: 0.25)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Formatting helpers (shared between old and new display paths)
# ---------------------------------------------------------------------------

_SUFFIX_RE = re.compile(r"\s+(?:jr|sr|ii|iii|iv)$", re.IGNORECASE)


def _norm(name: str) -> str:
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return re.sub(r"\.", "", name).lower().strip()


def _props_lookup(
    props: dict[tuple[str, str], dict],
    name: str,
    prop_type: str,
) -> dict:
    key = _norm(name)
    rec = props.get((key, prop_type), {})
    if not rec:
        stripped = _SUFFIX_RE.sub("", key).strip()
        if stripped != key:
            rec = props.get((stripped, prop_type), {})
    return rec


def _f(val: Any, decimals: int = 1) -> str:
    if val is None:
        return "---"
    try:
        f = float(val)
        if f != f:
            return "---"
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return "---"


def _edge(pred: Any, line: Any) -> str:
    try:
        diff = float(pred) - float(line)
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.1f}"
    except (TypeError, ValueError):
        return "    "


def _price_str(price: Any) -> str:
    if price is None:
        return "    "
    try:
        p = int(price)
        return f"+{p}" if p > 0 else str(p)
    except (TypeError, ValueError):
        return "    "


# ---------------------------------------------------------------------------
# Legacy display (used in prediction-only fallback when no odds key is set)
# ---------------------------------------------------------------------------

def _show_game(
    game: dict[str, Any],
    results_df: Any,
    props: dict[tuple[str, str], dict[str, Any]],
) -> None:
    home = game["home_team_name"]
    away = game["away_team_name"]

    print(f"\n{'═' * 105}")
    print(f"  {away}  @  {home}   [{game['status']}]")
    print(f"{'═' * 105}")

    header = (
        f"{'Player':<26} {'Tm':>3} {'Min':>5}  "
        f"{'Pred':>5} {'Line':>5} {'Edge':>5}  "
        f"{'Pred':>5} {'Line':>5} {'Edge':>5}  "
        f"{'Pred':>5} {'Line':>5} {'Edge':>5}"
    )
    sub = (
        f"{'':26} {'':3} {'':5}  "
        f"{'── PTS ──':>17}  "
        f"{'── REB ──':>17}  "
        f"{'── AST ──':>17}"
    )
    print(sub)
    print(header)
    print("─" * 105)

    for _, row in results_df.iterrows():
        name = str(row.get("player_name", ""))
        tm = str(row.get("team_abbr", ""))

        pred_pts = row.get("pred_pts")
        pred_reb = row.get("pred_reb")
        pred_ast = row.get("pred_ast")
        pred_min = row.get("pred_min")

        pts_rec = _props_lookup(props, name, "points")
        reb_rec = _props_lookup(props, name, "rebounds")
        ast_rec = _props_lookup(props, name, "assists")

        pts_line = pts_rec.get("line")
        reb_line = reb_rec.get("line")
        ast_line = ast_rec.get("line")

        if props and pts_line is None and reb_line is None and ast_line is None:
            continue

        print(
            f"{name[:25]:<26} {tm:>3} {_f(pred_min):>5}  "
            f"{_f(pred_pts):>5} {_f(pts_line):>5} {_edge(pred_pts, pts_line):>5}  "
            f"{_f(pred_reb):>5} {_f(reb_line):>5} {_edge(pred_reb, reb_line):>5}  "
            f"{_f(pred_ast):>5} {_f(ast_line):>5} {_edge(pred_ast, ast_line):>5}"
        )

    print()

    # Alt-line probability tables — only rendered when QuantileEnsemble models are loaded.
    _ALT_PROPS = [
        ("POINTS",   "pts", "points",   [10, 15, 20, 25, 30, 35]),
        ("REBOUNDS", "reb", "rebounds", [4, 6, 8, 10, 12]),
        ("ASSISTS",  "ast", "assists",  [4, 6, 8, 10]),
    ]
    for title, stat_prefix, prop_type, thresholds in _ALT_PROPS:
        col_names = [f"{stat_prefix}_prob_{t}" for t in thresholds]
        if not any(c in results_df.columns for c in col_names):
            continue
        header_cols = "  ".join(f"{t}+".rjust(5) for t in thresholds)
        print(f"── {title} ALT-LINES ──")
        print(f"{'Player':<26}  {header_cols}")
        print("─" * (28 + len(thresholds) * 7))
        showed_any = False
        for _, row in results_df.iterrows():
            name = str(row.get("player_name", ""))
            if props and not _props_lookup(props, name, prop_type).get("line"):
                continue
            prob_strs = []
            for col in col_names:
                val = row.get(col)
                if val is None or (isinstance(val, float) and val != val):
                    prob_strs.append("  ---")
                else:
                    prob_strs.append(f"{float(val) * 100:4.0f}%")
            print(f"{name[:25]:<26}  {'  '.join(prob_strs)}")
            showed_any = True
        if showed_any:
            print()

    if not any(props):
        print("  Note: prop lines not available (add THE_ODDS_API_KEY to .env)")


# ---------------------------------------------------------------------------
# EV display helpers
# ---------------------------------------------------------------------------

_STAT_LABEL = {"points": "PTS", "rebounds": "REB", "assists": "AST"}

_COL_W = 95  # total table width


def _display_opportunities(
    opps: list[BetOpportunity],
    title: str,
    args: argparse.Namespace,
) -> None:
    print(f"\n{'═' * _COL_W}")
    print(f"  {title}")
    print(f"{'═' * _COL_W}")

    if not opps:
        print("  No opportunities found above the edge threshold.\n")
        return

    header = (
        f"  {'#':>3}  {'Player':<22} {'Tm':>3}  {'Stat':<4} "
        f"{'Line':>6} {'Side':>5} {'Odds':>5} {'Edge':>6} {'EV':>7} "
        f"{'Kelly':>6} {'Pred':>6}"
    )
    print(header)
    print("  " + "─" * (_COL_W - 2))

    for i, opp in enumerate(opps, 1):
        o = opp.offer
        odds_val = o.over_odds if opp.side == "over" else (o.under_odds or o.over_odds)
        stake = args.bankroll * args.kelly_fraction * opp.kelly_fraction
        alt_tag = " [alt]" if o.is_alt else ""

        row1 = (
            f"  {i:>3}  {o.player_name[:21]:<22} {o.team[:3]:>3}  "
            f"{_STAT_LABEL.get(o.stat, o.stat[:4]):<4} "
            f"{o.line:>6.1f} {opp.side:>5} {_price_str(odds_val):>5} "
            f"{opp.edge:>6.1%} {opp.ev_per_unit:>7.3f} "
            f"{opp.kelly_fraction:>6.3f} {opp.pred_median:>6.1f}"
        )
        row2 = (
            f"       P({opp.side})={opp.model_prob:.0%}  "
            f"Fair={opp.fair_prob:.0%}  "
            f"Book=DraftKings{alt_tag}  "
            f"Stake≈${stake:.0f}"
        )
        print(row1)
        print(row2)

    print()


def _print_header() -> None:
    print()
    print("┌─────────────────────────────────────────────────────┐")
    print("│           NBA Prop Predictor — EV Edition           │")
    print("└─────────────────────────────────────────────────────┘")
    print()
    print("  ⚠  WARNINGS (displayed unconditionally)")
    print("  ─────────────────────────────────────────────────────")
    print("  • Rebounds and assists models have no out-of-sample")
    print("    validation. Edges shown may not be real.")
    print("  • Points models validated on 2021-22 data only.")
    print("  • Recommendations use 1-book pricing (DraftKings).")
    print("    Better prices may exist elsewhere.")
    print("  • Calibration status is shown after data loads.")
    print()


def _print_budget(budget: TheOddsApiBudget) -> None:
    remaining = budget.remaining()
    if remaining is None:
        print("  Credits remaining: unknown (no calls recorded yet this month)")
    else:
        nights_left = remaining // 9 if remaining > 0 else 0  # ~9 credits/night typical
        print(f"  Credits remaining: {remaining}  (~{nights_left} nights at typical usage)")
        if remaining < 100:
            print("  ⚠  LOW CREDITS — consider skipping deep dives today")
    print()


def _print_footer(budget: TheOddsApiBudget, credits_at_start: int | None) -> None:
    remaining = budget.remaining()
    if credits_at_start is not None and remaining is not None:
        consumed = credits_at_start - remaining
        print(f"  Credits consumed this session: {consumed}")
    if remaining is not None:
        print(f"  Credits remaining: {remaining}")
    print()


# ---------------------------------------------------------------------------
# Player lookup builders
# ---------------------------------------------------------------------------

def _build_player_lookups(
    data: dict,
) -> tuple[dict[str, int], dict[int, str]]:
    """Build normalised-name→id and id→team-abbr from features data."""
    from collection.utils import normalise_name

    name_to_id: dict[str, int] = {}
    pid_to_team: dict[int, str] = {}

    all_logs = data.get("all_logs")
    if all_logs is None or all_logs.empty:
        return name_to_id, pid_to_team

    latest = (
        all_logs.sort_values("game_date")
        .drop_duplicates("player_id", keep="last")
    )
    for _, row in latest.iterrows():
        pid = int(row["player_id"])
        name = str(row.get("player_name", ""))
        if name:
            name_to_id[normalise_name(name)] = pid
        team = str(row.get("team_abbr", ""))
        if team and team != "nan":
            pid_to_team[pid] = team

    return name_to_id, pid_to_team


# ---------------------------------------------------------------------------
# Prediction builder (all games upfront)
# ---------------------------------------------------------------------------

def _build_all_predictions(
    data: dict,
) -> tuple[dict[tuple[int, str], QuantilePrediction], dict[int, str]]:
    """Build quantile predictions for every player in every game today.

    Returns
    -------
    predictions : {(player_id, stat): QuantilePrediction}
    pid_to_team : {player_id: team_abbr}  (updated from features data)
    """
    import pandas as pd

    predictions: dict[tuple[int, str], QuantilePrediction] = {}
    pid_to_team: dict[int, str] = {}
    models = data["models"]
    calibration_maps = data.get("calibration_maps")

    print("  Building feature predictions for all players...")
    for game in data["games"]:
        home_roster = get_team_roster(game["home_team_id"])
        away_roster = get_team_roster(game["away_team_id"])

        features_df = build_features_for_game(
            game=game,
            all_logs=data["all_logs"],
            team_stats=data["team_stats"],
            player_season_stats=data["player_stats"],
            prior_season_stats=data["prior_stats"],
            positions=data["positions"],
            home_roster_ids=home_roster,
            away_roster_ids=away_roster,
            dff_minutes=data.get("dff_minutes"),
            minutes_model=data.get("minutes_model"),
        )

        if features_df.empty:
            continue

        for _, row in features_df.iterrows():
            pid = row.get("player_id")
            if not pid:
                continue
            pid = int(pid)

            team = str(row.get("team_abbr", ""))
            if team and team != "nan":
                pid_to_team[pid] = team

            qpreds = predict_quantiles(models, pd.DataFrame([row]), calibration_maps)
            for stat, qpred in qpreds.items():
                predictions[(pid, stat)] = qpred

    n_players = len({pid for pid, _ in predictions})
    print(f"  {n_players} players × {len({'points','rebounds','assists'})} stats predicted.\n")
    return predictions, pid_to_team


# ---------------------------------------------------------------------------
# Interactive game selection for deep dives
# ---------------------------------------------------------------------------

def _select_games_for_deep_dive(
    events: list[dict[str, str]],
    all_offers: list[MarketOffer],
    standard_opps: list[BetOpportunity],
    budget: TheOddsApiBudget,
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    """Prompt user to select games for alt-line deep dives.

    Returns list of event dicts selected (up to args.max_deep_games).
    """
    # Count +EV standard opps per event
    opp_by_event: dict[str, int] = {}
    for opp in standard_opps:
        eid = opp.offer.game_id
        opp_by_event[eid] = opp_by_event.get(eid, 0) + 1

    # Only show events that actually returned any offers
    events_with_offers = [e for e in events if any(o.game_id == e["id"] for o in all_offers)]
    if not events_with_offers:
        return []

    cost_each = estimate_call_cost(6)
    print(f"\n{'─' * 65}")
    print(f"  DEEP DIVE SELECTION  ({cost_each} credits each, max {args.max_deep_games})")
    print(f"{'─' * 65}")
    for i, ev in enumerate(events_with_offers, 1):
        n = opp_by_event.get(ev["id"], 0)
        game_str = f"{ev['away_team']:<22} @ {ev['home_team']}"
        print(f"  {i:>2}.  {game_str}  [{n:>2} +EV standard opp(s)]")
    print(f"{'─' * 65}")

    total_remaining = budget.remaining()
    print("  Enter comma-separated numbers to deep-dive, or blank to skip.")
    if total_remaining is not None:
        print(f"  ({total_remaining} credits remaining)")
    print("  > ", end="", flush=True)

    try:
        raw = input().strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return []

    if not raw:
        return []

    selected: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for part in raw.split(","):
        try:
            idx = int(part.strip()) - 1
        except ValueError:
            continue
        if 0 <= idx < len(events_with_offers):
            ev = events_with_offers[idx]
            if ev["id"] not in seen_ids:
                selected.append(ev)
                seen_ids.add(ev["id"])

    if len(selected) > args.max_deep_games:
        print(f"  Capped at {args.max_deep_games} game(s).")
        selected = selected[: args.max_deep_games]

    total_cost = cost_each * len(selected)
    if total_remaining is not None and total_remaining - total_cost < 50:
        print(
            f"\n  ⚠  {len(selected)} deep dive(s) = {total_cost} credits "
            f"({total_remaining} remaining → {total_remaining - total_cost} after). "
            f"Continue? [y/N] ",
            end="",
        )
        try:
            if input().strip().lower() != "y":
                return []
        except (EOFError, KeyboardInterrupt):
            return []

    return selected


# ---------------------------------------------------------------------------
# Data loading (base data only — odds fetched separately)
# ---------------------------------------------------------------------------

def _load_all_data() -> dict[str, Any]:
    season = current_season()
    prev = prior_season(season)

    print(f"Season: {season}  |  Prior: {prev}")
    print()

    print("[1/5] Fetching game schedule...")
    try:
        games = get_todays_games()
    except Exception as exc:
        print(f"\n  Could not reach the NBA schedule API: {exc}")
        return {}
    if not games:
        print("      No NBA games scheduled for today.")
        return {}
    print(f"      {len(games)} game(s) today.")

    print("[2/5] Fetching season game logs (all players)...")
    try:
        all_logs = get_season_game_logs(season)
    except Exception as exc:
        print(f"\n  Failed to fetch game logs: {exc}")
        return {}
    print(f"      {len(all_logs):,} player-game rows.")

    print("[3/5] Fetching team stats...")
    team_stats = get_team_stats(season)
    if team_stats.empty:
        print("      API unavailable — deriving stats from game logs (pace/rating will be approximate).")
        team_stats = derive_team_stats_from_logs(all_logs)
    if team_stats.empty:
        print("      WARNING: team stats unavailable — pace/rating features will be missing.")
    else:
        print(f"      {len(team_stats)} teams.")
    pts_allowed = compute_pts_allowed(all_logs)
    team_stats = team_stats.merge(pts_allowed, on="team_id", how="left")

    print("[4/5] Fetching player stats (current + prior season)...")
    try:
        player_stats = get_player_season_stats(season)
        prior_stats = get_player_season_stats(prev)
    except Exception as exc:
        print(f"\n  Failed to fetch player stats: {exc}")
        return {}
    print(f"      {len(player_stats)} current / {len(prior_stats)} prior season players.")

    print("[5/5] Loading positions + models...")
    positions = get_positions_from_db()
    models = load_models()
    if not models:
        print("\n  No trained models found — run `python pipeline.py` first.")
        return {}

    calibration_maps = load_calibration_maps()
    if len(calibration_maps) == 3:
        print(f"      Calibration maps loaded for all stats (points, rebounds, assists).")
    elif calibration_maps:
        missing = [p for p in ["points", "rebounds", "assists"] if p not in calibration_maps]
        print(f"      Calibration maps loaded for: {', '.join(calibration_maps)}")
        print(f"      WARNING: missing calibration for: {', '.join(missing)}")
    else:
        print("      WARNING: no calibration maps found — probabilities are uncalibrated.")
        print("               Run `python -m models.calibrate` to fix this.")

    dff_minutes = get_projected_minutes(all_logs=all_logs)
    minutes_model = None
    minutes_path = ROOT / "models" / "results" / "minutes" / "lightgbm.pkl"
    if minutes_path.exists():
        try:
            import joblib
            minutes_model = joblib.load(minutes_path)
            print(f"      Minutes hurdle model loaded from {minutes_path.name}.")
        except Exception as exc:
            print(f"      Could not load minutes model: {exc}")

    print()
    return {
        "games": games,
        "all_logs": all_logs,
        "team_stats": team_stats,
        "player_stats": player_stats,
        "prior_stats": prior_stats,
        "positions": positions,
        "models": models,
        "calibration_maps": calibration_maps,
        "dff_minutes": dff_minutes,
        "minutes_model": minutes_model,
    }


# ---------------------------------------------------------------------------
# Prediction-only fallback (no odds key set)
# ---------------------------------------------------------------------------

def _run_prediction_only(data: dict) -> None:
    """Original game-by-game prediction display, no EV ranking."""
    games = data["games"]

    while True:
        print(f"{'─' * 50}")
        print("TODAY'S GAMES")
        print(f"{'─' * 50}")
        for i, g in enumerate(games, 1):
            print(f"  {i:>2}.  {g['away_team_name']:<30} @  {g['home_team_name']}")
        print(f"{'─' * 50}")
        print("   0.  Exit")

        try:
            choice = input("\nSelect a game: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if choice == "0":
            break

        try:
            idx = int(choice) - 1
            if idx < 0 or idx >= len(games):
                raise ValueError
        except ValueError:
            print("  Invalid choice.\n")
            continue

        game = games[idx]
        print(f"\nBuilding features for {game['away_team_name']} @ {game['home_team_name']}...")

        home_roster = get_team_roster(game["home_team_id"])
        away_roster = get_team_roster(game["away_team_id"])
        features_df = build_features_for_game(
            game=game,
            all_logs=data["all_logs"],
            team_stats=data["team_stats"],
            player_season_stats=data["player_stats"],
            prior_season_stats=data["prior_stats"],
            positions=data["positions"],
            home_roster_ids=home_roster,
            away_roster_ids=away_roster,
            dff_minutes=data.get("dff_minutes"),
            minutes_model=data.get("minutes_model"),
        )

        if features_df.empty:
            print("  No player data found for this game.")
            continue

        results_df = predict(features_df, data["models"], data.get("calibration_maps"))
        _show_game(game, results_df, {})

        input("  [Press Enter to return to game list]")
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    _print_header()
    print("Loading data... (30–90 seconds on first run)\n")

    data = _load_all_data()
    if not data:
        print("Nothing to do — exiting.")
        return

    odds_key = os.getenv("THE_ODDS_API_KEY", "").strip()
    if not odds_key:
        print("  THE_ODDS_API_KEY not set — running in prediction-only mode.\n")
        _run_prediction_only(data)
        return

    budget = TheOddsApiBudget()
    _print_budget(budget)
    credits_at_start = budget.remaining()

    # ── Build player lookups and quantile predictions ──────────────────────
    name_to_id, pid_to_team_base = _build_player_lookups(data)
    predictions, pid_to_team_feat = _build_all_predictions(data)
    pid_to_team = {**pid_to_team_base, **pid_to_team_feat}

    # ── Get today's event list from The Odds API ───────────────────────────
    print("  Fetching DraftKings event list (0 credits)...")
    try:
        events = get_todays_events(odds_key)
    except Exception as exc:
        print(f"  Could not fetch events from The Odds API: {exc}")
        _run_prediction_only(data)
        return

    if not events:
        print("  No NBA events found on The Odds API for today.")
        _run_prediction_only(data)
        return
    print(f"  {len(events)} event(s) found.\n")

    # ── Broad sweep: standard lines for all games ──────────────────────────
    std_cost = estimate_call_cost(3) * len(events)
    print(f"  Fetching standard lines for {len(events)} game(s)  [{std_cost} credits]...")
    try:
        check_budget(budget, std_cost)
    except BudgetExhaustedError as exc:
        print(f"  Budget check failed: {exc}")
        return

    all_standard_offers = fetch_standard_lines_all_games(
        odds_key, events, name_to_id, budget, pid_to_team
    )

    if not all_standard_offers:
        print("  DraftKings has not posted standard lines for today yet.")
        _run_prediction_only(data)
        return
    print(f"  {len(all_standard_offers)} standard-line market(s) returned.\n")

    # ── Score standard-line opportunities ─────────────────────────────────
    standard_opps = rank_opportunities(all_standard_offers, predictions, args.min_edge)
    if args.stat:
        standard_opps = [o for o in standard_opps if o.offer.stat == args.stat]
    standard_opps = standard_opps[: args.max_bets]

    _display_opportunities(standard_opps, "STANDARD LINES — RANKED OPPORTUNITIES", args)

    if args.no_deep_dive:
        _print_footer(budget, credits_at_start)
        return

    # ── Interactive deep dive selection ────────────────────────────────────
    selected_events = _select_games_for_deep_dive(
        events, all_standard_offers, standard_opps, budget, args
    )

    if not selected_events:
        _print_footer(budget, credits_at_start)
        return

    # ── Deep dive: alt lines for selected games ────────────────────────────
    all_alt_opps: list[BetOpportunity] = []
    for ev in selected_events:
        game_str = f"{ev['away_team']} @ {ev['home_team']}"
        print(f"\n  Deep dive: {game_str}  [6 credits]")
        alt_offers = fetch_alt_lines_for_game(odds_key, ev, name_to_id, budget, pid_to_team)
        alt_only = [o for o in alt_offers if o.is_alt]
        alt_opps = rank_opportunities(alt_only, predictions, args.min_edge)
        if args.stat:
            alt_opps = [o for o in alt_opps if o.offer.stat == args.stat]
        all_alt_opps.extend(alt_opps)

    all_alt_opps.sort(key=lambda x: x.ev_per_unit, reverse=True)
    all_alt_opps = all_alt_opps[: args.max_bets]

    _display_opportunities(all_alt_opps, "ALT-LINE BETS", args)

    _print_footer(budget, credits_at_start)


if __name__ == "__main__":
    main()
