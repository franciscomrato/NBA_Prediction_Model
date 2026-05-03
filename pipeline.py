"""End-to-end orchestrator for the NBA prop prediction system."""

from __future__ import annotations

import argparse

from db.schema import create_tables
from features.assemble import add_predicted_minutes, assemble_dataset, create_prop_datasets


def run_pipeline(
    skip_collection: bool = False,
    derive_injury_proxies: bool = False,
    collect_odds: bool = False,
) -> None:
    """Run schema creation, collection, feature assembly, training, and reporting."""
    print("Step 1: Creating database schema...")
    create_tables()
    step = 2

    if not skip_collection:
        from collection.collect_advanced_stats import collect_advanced_stats
        from collection.collect_game_logs import collect_game_logs
        from collection.collect_injuries import collect_injury_proxies
        from collection.collect_team_stats import collect_team_stats

        print(f"Step {step}: Collecting game logs from free source files...")
        collect_game_logs()
        step += 1

        print(f"Step {step}: Collecting advanced stats...")
        collect_advanced_stats()
        step += 1

        print(f"Step {step}: Collecting team stats...")
        collect_team_stats()
        step += 1

        if derive_injury_proxies:
            print(f"Step {step}: Deriving injury proxy table...")
            collect_injury_proxies()
            step += 1

        if collect_odds:
            from collection.collect_odds import collect_odds

            print(f"Step {step}: Collecting historical odds (optional)...")
            collect_odds()
            step += 1

    print(f"Step {step}: Assembling feature datasets...")
    master_df = assemble_dataset()
    step += 1

    print(f"Step {step}: Setting pred_min to actual minutes for training...")
    master_df = add_predicted_minutes(master_df)
    step += 1

    datasets = create_prop_datasets(master_df)

    print(f"Step {step}: Training and benchmarking models...")
    from models.train import train_all_models

    results = train_all_models(datasets)
    step += 1

    print(f"Step {step}: Saving results...")
    from models.evaluate import save_results

    save_results(results)
    step += 1

    print(f"Step {step}: Fitting probability calibration maps...")
    from models.calibrate import calibrate_prop

    cal_summary: list[str] = []
    for prop in ["points", "rebounds", "assists"]:
        metrics = calibrate_prop(prop, plot=True)
        if metrics:
            cal_ece = metrics.get("cal_ece", float("nan"))
            status = "OK" if cal_ece < 0.02 else "MARGINAL" if cal_ece < 0.03 else "POOR"
            cal_summary.append(f"{prop}: ECE={cal_ece:.4f} [{status}]")
    if cal_summary:
        print("\nCalibration ECE (test set): " + "  |  ".join(cal_summary))
    step += 1

    print("\nPipeline complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="Skip data collection and use existing local database tables.",
    )
    parser.add_argument(
        "--derive-injury-proxies",
        action="store_true",
        help="Create the optional injury_proxies table during collection.",
    )
    parser.add_argument(
        "--collect-odds",
        action="store_true",
        help="Optionally collect odds tables (not required for stat prediction training).",
    )
    args = parser.parse_args()
    run_pipeline(
        skip_collection=args.skip_collection,
        derive_injury_proxies=args.derive_injury_proxies,
        collect_odds=args.collect_odds,
    )
