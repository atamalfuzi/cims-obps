"""Separate the two OBPS signals: the price on every tonne, and the free allocation.

Re-solves one accepted year at its accepted price(s) with the output rebate
(benchmark x price) removed from CIMS costs. Emissions stay fully priced, and credit
accounting still uses the real benchmarks, so the difference from the accepted year is
what the "allowed" emissions do to output, technology choice and credit positions.

Reads an accepted national (CIMS.obps_baseline) or multi-market (CIMS.obps_multimarket)
run folder and never writes into it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from CIMS.obps import load_activity_units
from CIMS.obps_baseline import (
    HVAC_EXISTING_STEAM_PHASEOUT_PATH,
    HVAC_STEAM_CAP_PATH,
    LOCAL_OBPS_PATH,
    MODEL_PATH,
    market_benchmarks,
)
from CIMS.obps_market import evaluate_candidate, load_tax_targets, node_sector
from CIMS.obps_multimarket import assign_markets, load_market_map


COMPARED = ["activity", "actual_emissions", "allocated_permits", "credits_bought", "credits_sold"]


def compare_accounts(with_rebate: pd.DataFrame, without_rebate: pd.DataFrame) -> pd.DataFrame:
    """Account-by-account effect of the rebate: accepted run minus the no-rebate run."""
    keys = ["bench_node", "prov", "year"]
    merged = with_rebate[keys + COMPARED].merge(
        without_rebate[keys + COMPARED],
        on=keys,
        how="outer",
        suffixes=("_with_rebate", "_no_rebate"),
        validate="one_to_one",
    )
    merged.insert(1, "sector", node_sector(merged["bench_node"]))
    for column in COMPARED:
        merged[f"{column}_rebate_effect"] = (
            merged[f"{column}_with_rebate"] - merged[f"{column}_no_rebate"]
        )
    return merged


def run_allocation_effect(
    run_dir: str | Path,
    year: int,
    checkpoint_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    retire_existing_hvac_steam: bool | None = None,
) -> dict:
    run_dir = Path(run_dir)
    status = json.loads((run_dir / str(year) / "status.json").read_text(encoding="utf-8"))
    if not status["cleared"]:
        raise ValueError(f"{year} is not an accepted year in {run_dir}")
    output_dir = Path(output_dir or Path("results/obps/allocation_effect") / run_dir.name)
    if output_dir.resolve() == run_dir.resolve():
        raise ValueError("output_dir must not be the accepted run folder")
    if checkpoint_path is None:
        prior = json.loads(
            (run_dir / str(year - 5) / "status.json").read_text(encoding="utf-8")
        )
        checkpoint_path = prior["checkpoint"]

    benchmarks = market_benchmarks(LOCAL_OBPS_PATH)
    targets = load_tax_targets(LOCAL_OBPS_PATH, year, exclude_node_suffixes=(".Mining",))
    config_path = run_dir / "run_configuration.json"
    if config_path.exists():  # multi-market run
        settings = json.loads(config_path.read_text(encoding="utf-8"))["settings"]
        market_map = load_market_map(run_dir / "market_map.csv")
        benchmarks = assign_markets(benchmarks, market_map)
        targets = assign_markets(targets, market_map)
        price = status["market_prices"]
    else:  # national run: its status.json carries the solver settings
        settings = status
        price = float(status["market_price"])
    if retire_existing_hvac_steam is None:
        retire_existing_hvac_steam = settings.get("retire_existing_hvac_steam", True)

    result = evaluate_candidate(
        Path(checkpoint_path).read_bytes(),
        price,
        year,
        benchmarks,
        targets,
        load_activity_units(MODEL_PATH, benchmarks["bench_node"]),
        run_kwargs={
            "equilibrium_threshold": 0.05,
            "max_iterations": settings["max_model_iterations"],
            "market_share_relaxation": settings["market_share_relaxation"],
            "price_relaxation": settings["price_relaxation"],
        },
        candidate_policy_paths=[
            HVAC_STEAM_CAP_PATH,
            *([HVAC_EXISTING_STEAM_PHASEOUT_PATH] if retire_existing_hvac_steam else []),
        ],
        zero_lcc_benchmarks=True,
    )
    accepted = pd.read_csv(run_dir / str(year) / "credits_node_year.csv")
    active = lambda accounts: accounts[accounts["market_active"]]
    comparison = compare_accounts(active(accepted), active(result["accounts"]))
    by_sector = comparison.groupby(["sector", "year"], as_index=False).sum(numeric_only=True)
    # Activity units differ between accounts, so a sector total of activity means nothing.
    by_sector = by_sector.drop(columns=[c for c in by_sector if c.startswith("activity")])

    year_dir = output_dir / str(year)
    year_dir.mkdir(parents=True, exist_ok=True)
    result["accounts"].to_csv(year_dir / "credits_node_year_no_rebate.csv", index=False)
    comparison.to_csv(year_dir / "rebate_effect_by_account.csv", index=False)
    by_sector.to_csv(year_dir / "rebate_effect_by_sector.csv", index=False)
    summary = {
        "year": year,
        "source_run": str(run_dir),
        "input_checkpoint": str(checkpoint_path),
        "market_price": price,
        "model_converged": bool(result["model_converged"]),
        "zeroed_lcc_benchmarks": result["zeroed_lcc_benchmarks"],
        "emissions_with_rebate": float(comparison["actual_emissions_with_rebate"].sum()),
        "emissions_no_rebate": float(comparison["actual_emissions_no_rebate"].sum()),
    }
    (year_dir / "status.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        # Same reason as CIMS.obps_baseline: string-hash order moves results by about 2e-5.
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        sys.exit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=env))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="accepted run, e.g. results/obps/rolling_final_v5")
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--checkpoint", help="checkpoint of year-5; needed for the first forecast year")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--retire-existing-hvac-steam", action=argparse.BooleanOptionalAction, default=None
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            run_allocation_effect(
                arguments.run_dir,
                arguments.year,
                arguments.checkpoint,
                arguments.output_dir,
                arguments.retire_existing_hvac_steam,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
