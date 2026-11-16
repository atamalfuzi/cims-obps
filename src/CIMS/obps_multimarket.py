"""Clear several OBPS credit markets together: one CIMS solve per trial, one price per market.

A market is any set of (province, sector) accounts named in a market-map CSV, so the same
file expresses sector markets, provincial or regional markets, and which provinces may trade
(linked provinces share a market_id). The single national search in CIMS.obps_market and
CIMS.obps_baseline uses the same search rule; a one-market map reproduces its price sequence.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from CIMS import obps_market
from CIMS.obps import ELECTRICITY_NODE_SUFFIXES, load_activity_units
from CIMS.obps_baseline import (
    HVAC_EXISTING_STEAM_PHASEOUT_PATH,
    HVAC_STEAM_CAP_PATH,
    LOCAL_OBPS_PATH,
    MODEL_PATH,
    SOURCE_HEADLINE,
    YEARS,
    _compact_checkpoint_model,
    _file_sha256,
    _run_configuration_id,
    audit_local_obps_inputs,
    market_benchmarks,
)
from CIMS.obps_market import (
    BANKING_MODES,
    TERMINAL_BANK_MODES,
    ReusableYearModel,
    _next_systematic_candidate,
    load_tax_targets,
    node_sector,
    settle_bank,
    usable_bank,
)


MARKET_MAP_COLUMNS = ["prov", "sector", "market_id"]
ANY = "*"


def _read_csv(path: str | Path, required, label: str, **kwargs) -> pd.DataFrame:
    """Read an input CSV (`#` lines are comments) and check its required columns."""
    frame = pd.read_csv(path, comment="#", **kwargs)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} {path} is missing columns: {', '.join(missing)}")
    return frame


def load_market_map(path: str | Path) -> pd.DataFrame:
    """Read a prov,sector,market_id CSV. `*` matches every province or every sector."""
    frame = _read_csv(path, MARKET_MAP_COLUMNS, "Market map", dtype="string")
    frame = frame[MARKET_MAP_COLUMNS].apply(lambda column: column.str.strip())
    frame["prov"] = frame["prov"].str.upper()
    if frame.isna().any().any() or frame.eq("").any().any():
        raise ValueError(f"Market map {path} has blank cells")
    if frame.duplicated(["prov", "sector"]).any():
        raise ValueError(f"Market map {path} maps a province/sector pair twice")
    return frame.reset_index(drop=True)


def assign_markets(frame: pd.DataFrame, market_map: pd.DataFrame) -> pd.DataFrame:
    """Add `market_id` from each row's province and sector; the most specific rule wins."""
    lookup = {
        (row.prov, row.sector.casefold()): row.market_id
        for row in market_map.itertuples(index=False)
    }
    provinces = frame["prov"].astype("string").str.strip().str.upper()
    sectors = node_sector(frame["bench_node"]).str.casefold()
    markets = []
    for province, sector in zip(provinces, sectors):
        for key in ((province, sector), (province, ANY), (ANY, sector), (ANY, ANY)):
            if key in lookup:
                markets.append(lookup[key])
                break
        else:
            raise ValueError(f"No market is defined for {province} / {sector}")
    return frame.assign(market_id=markets)


def apply_benchmark_overrides(benchmarks: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Change accounting benchmarks from a CSV, row by row in file order.

    Columns: bench_node_suffix, year (blank = all), and scale (multiply) or value (replace);
    optional prov (blank or * = all). For what-if runs on the credit accounts only; the
    rebate inside CIMS costs is unchanged.
    """
    overrides = pd.read_csv(path, comment="#")
    missing = sorted({"bench_node_suffix", "year"} - set(overrides.columns))
    if missing or not {"scale", "value"} & set(overrides.columns):
        raise ValueError(
            f"Benchmark overrides {path} needs bench_node_suffix, year and scale or value"
        )
    benchmarks = benchmarks.copy()
    provinces = (
        benchmarks["prov"].astype("string").str.strip().str.upper()
        if "prov" in overrides
        else None
    )
    for row in overrides.to_dict("records"):
        selected = benchmarks["bench_node"].str.endswith(str(row["bench_node_suffix"]))
        if pd.notna(row["year"]):
            selected &= benchmarks["year"].eq(int(row["year"]))
        prov = row.get("prov")
        if provinces is not None and pd.notna(prov) and str(prov).strip() not in ("", ANY):
            selected &= provinces.eq(str(prov).strip().upper())
        if not selected.any():
            raise ValueError(
                f"Benchmark override matches nothing: {row.get('prov', '')} "
                f"{row['bench_node_suffix']} {row['year']}"
            )
        value = row.get("value")
        if value is not None and pd.notna(value):
            benchmarks.loc[selected, "benchmark_intensity"] = float(value)
        else:
            benchmarks.loc[selected, "benchmark_intensity"] *= float(row["scale"])
    return benchmarks


def apply_electricity_rates(benchmarks: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Give electricity in a province one benchmark, from a prov,year,rate[,scope] CSV.

    scope "all" (default): every MWh gets the rate and renewable generation earns credits
    (Alberta TIER: good-as-best-gas for all opted-in plants). scope "fossil": only fossil
    generation gets the rate, other generation gets nothing (Ontario EPS Method B).
    scope "coal", "oil" or "gas": that fuel's standard only (SK, NB, NS tables); fuels not
    named keep their technology benchmark. Replaces the fuel-specific technology benchmarks for
    that province and year. Accounting only.
    """
    rates = _read_csv(path, {"prov", "year", "rate"}, "Electricity rates")
    benchmarks = benchmarks.copy()
    benchmarks["electricity_rate"] = math.nan
    benchmarks["electricity_rate_scope"] = "all"
    benchmarks["electricity_fuel_rates"] = [{} for _ in range(len(benchmarks))]
    provinces = benchmarks["prov"].astype("string").str.strip().str.upper()
    electricity = benchmarks["bench_node"].str.endswith(ELECTRICITY_NODE_SUFFIXES)
    for row in rates.itertuples(index=False):
        selected = (
            electricity
            & provinces.eq(str(row.prov).strip().upper())
            & benchmarks["year"].eq(int(row.year))
        )
        if not selected.any():
            raise ValueError(f"Electricity rate matches no node: {row.prov} {row.year}")
        scope = getattr(row, "scope", "all")
        scope = "all" if pd.isna(scope) else str(scope).strip().casefold()
        if scope in {"coal", "oil", "gas"}:
            if benchmarks.loc[selected, "electricity_rate"].notna().any():
                raise ValueError(f"Electricity rates mix one rate and fuel standards: {row.prov} {row.year}")
            for index in benchmarks.index[selected]:
                benchmarks.at[index, "electricity_fuel_rates"] = {**benchmarks.at[index, "electricity_fuel_rates"], scope: float(row.rate)}
            continue
        if scope not in {"all", "fossil"}:
            raise ValueError(f"Electricity rate scope must be all, fossil, coal, oil or gas: {row.prov} {row.year} {scope}")
        if any(benchmarks.loc[selected, "electricity_fuel_rates"]):
            raise ValueError(f"Electricity rates mix one rate and fuel standards: {row.prov} {row.year}")
        benchmarks.loc[selected, "electricity_rate"] = float(row.rate)
        benchmarks.loc[selected, "electricity_rate_scope"] = scope
    return benchmarks


def _apply_part_rules(benchmarks, path, value_column, column, default, label) -> pd.DataFrame:
    """Set `column` from prov,bench_node_part,<value_column> rows.

    `bench_node_part` matches any node whose path contains `.<part>` (a sector name matches all
    its nodes). `*` in prov matches every province; province rows overwrite wildcard rows;
    unmatched nodes keep `default`.
    """
    rules = _read_csv(
        path, {"prov", "bench_node_part", value_column}, label,
        dtype={"prov": "string", "bench_node_part": "string"},
    )
    benchmarks = benchmarks.copy()
    benchmarks[column] = default
    provinces = benchmarks["prov"].astype("string").str.strip().str.upper()
    # Wildcard rows first so province-specific rows overwrite them.
    ordered = rules.assign(_wild=rules["prov"].str.strip().eq(ANY)).sort_values("_wild", ascending=False)
    for row in ordered.itertuples(index=False):
        selected = benchmarks["bench_node"].str.contains("." + str(row.bench_node_part).strip(), regex=False)
        if str(row.prov).strip() != ANY:
            selected &= provinces.eq(str(row.prov).strip().upper())
        if not selected.any():
            raise ValueError(f"{label} matches nothing: {row.prov} {row.bench_node_part}")
        benchmarks.loc[selected, column] = float(getattr(row, value_column))
    return benchmarks


def apply_coverage_shares(benchmarks: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Attach `coverage_share` (0-1, default 1) from a prov,bench_node_part,coverage_share CSV.

    The share of a node's output in OBPS-covered facilities; CIMS.obps_market.apply_coverage_share
    scales emissions and permits by it.
    """
    return _apply_part_rules(benchmarks, path, "coverage_share", "coverage_share", 1.0, "Coverage share")


def apply_plant_groups(benchmarks: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Attach `plant_spread` (0-1, default 0) from a prov,bench_node_part,spread CSV.

    CIMS.obps_market.apply_plant_spread splits each matched account into two equal plant groups
    at (1 - spread) and (1 + spread) times its intensity. Accounting only; the net is unchanged.
    """
    return _apply_part_rules(benchmarks, path, "spread", "plant_spread", 0.0, "Plant groups")


def load_initial_bank(path: str | Path, markets: set[str], first_year: int | None, banking: str):
    """Read market_id,vintage,credits[,min_price]: credits saved before the first model year.

    Returns (banks, min_prices). min_price (model dollars, one per market) is the lowest price at
    which holders sell banked credits (see bank_offered); it applies to the market's whole bank.
    first_year None skips the vintage check (a resumed run reads only the minimum prices).
    """
    frame = _read_csv(path, {"market_id", "vintage", "credits"}, "Initial bank")
    unknown = sorted(set(frame["market_id"].astype(str)) - markets)
    if unknown:
        raise ValueError(f"Initial bank names markets that are not in the map: {unknown}")
    banks: dict[str, dict[int, float]] = {}
    min_prices: dict[str, float] = {}
    for row in frame.itertuples(index=False):
        if "min_price" in frame and pd.notna(row.min_price):
            if min_prices.setdefault(str(row.market_id), float(row.min_price)) != float(row.min_price):
                raise ValueError(f"Initial bank gives two min_price values for {row.market_id}")
        vintage = int(row.vintage)
        if first_year is not None and not usable_bank({vintage: 1.0}, first_year, banking):
            raise ValueError(f"Initial bank vintage {vintage} cannot be used in {first_year} ({banking})")
        bank = banks.setdefault(str(row.market_id), {})
        bank[vintage] = bank.get(vintage, 0.0) + float(row.credits)
    return banks, min_prices


def bank_offered(available: float, price: float, min_price: float | None, ceiling: float) -> float:
    """Banked credits holders sell at `price`: none below min_price, all at the fund price.

    Holders' minimum prices are spread evenly between min_price and the ceiling, so the offer is
    continuous (the price search needs a continuous supply). No min_price: all of it, at any price.
    """
    if min_price is None or pd.isna(min_price):
        return available
    if ceiling <= min_price:
        return available if price >= ceiling else 0.0
    return available * min(max((price - min_price) / (ceiling - min_price), 0.0), 1.0)


def market_position(bought, generated, bank_usable, price, ceiling, *, offsets_curve=None,
                    use_limit=1.0, min_price=None) -> dict:
    """One market at one price: credits it needs and credits it can get.

    The price search and the year's ledger both use this, so they always agree. The use limit
    sends a share of the obligation straight to the fund; the rest must be met with credits.
    """
    banked = bank_offered(bank_usable, price, min_price, ceiling)
    offsets = offsets_at(offsets_curve, price)
    fund_minimum = bought * (1.0 - use_limit)
    return {
        "needed": bought - fund_minimum,
        "supply": generated + banked + offsets,
        "bank_offered": banked,
        "offsets_available": offsets,
        "fund_minimum": fund_minimum,
    }


def load_market_prices(path: str | Path) -> dict[int, dict[str, tuple[float, float]]]:
    """Optional fund_price and price_floor columns of the market rules, in model dollars.

    Returns {year: {market: (fund_price, price_floor)}}; a blank cell means no own value (the
    headline ceiling, or the run's floor, applies).
    """
    frame = pd.read_csv(path, comment="#")
    prices: dict[int, dict[str, tuple[float, float]]] = {}
    for row in frame.itertuples(index=False):
        fund = float(getattr(row, "fund_price", math.nan))
        floor = float(getattr(row, "price_floor", math.nan))
        if not (math.isnan(fund) and math.isnan(floor)):
            prices.setdefault(int(row.year), {})[str(row.market_id).strip()] = (fund, floor)
    return prices


def load_offset_supply(path: str | Path) -> dict[int, dict[str, list[tuple[float, float]]]]:
    """Read market_id,year,offsets[,price] into {year: {market: [(price, volume), ...]}}.

    See offsets_at for how the rows form a supply curve; a row without a price is available
    at any price.
    """
    frame = _read_csv(path, {"market_id", "year", "offsets"}, "Offset supply")
    if "price" not in frame:
        frame["price"] = 0.0
    supply: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for row in frame.itertuples(index=False):
        price = 0.0 if pd.isna(row.price) else float(row.price)
        supply.setdefault(int(row.year), {}).setdefault(str(row.market_id).strip(), []).append(
            (price, float(row.offsets))
        )
    return supply


def offsets_at(curve, price: float) -> float:
    """Offset volume available at a market price; a plain number means any price.

    The curve is cumulative and continuous: supply starts at 0 at $0, reaches each row's
    running total at that row's price, rises linearly in between, and is flat above the
    last price. A step curve would leave the market with no clearing price.
    """
    if curve is None:
        return 0.0
    if isinstance(curve, (int, float)):
        return float(curve)
    level, previous_price, available = 0.0, 0.0, 0.0
    for floor, volume in sorted(curve):
        if price >= floor:
            level += volume
            available = level
        elif floor > previous_price:
            return level + volume * (price - previous_price) / (floor - previous_price)
        previous_price = floor
    return available


def load_market_rules(path: str | Path) -> dict[int, dict[str, float]]:
    """Read market_id,year,credit_use_limit into {year: {market: limit}}.

    The limit (0-1) is the largest share of a buyer's obligation that credits and offsets
    may cover; the rest must be paid to the fund at the ceiling price (TIER 80-90%,
    federal OBPS 75% from 2022). Markets without a row have no limit.
    """
    frame = _read_csv(path, {"market_id", "year", "credit_use_limit"}, "Market rules")
    if not frame["credit_use_limit"].between(0, 1).all():
        raise ValueError(f"credit_use_limit must be between 0 and 1 in {path}")
    rules: dict[int, dict[str, float]] = {}
    for row in frame.itertuples(index=False):
        rules.setdefault(int(row.year), {})[str(row.market_id).strip()] = float(row.credit_use_limit)
    return rules


def _market_history(trials: list[dict], market: str) -> list[dict]:
    """One market's view of the joint trials: one row per price, converged and latest first."""
    by_price = {}
    for trial in trials:
        if trial["market_id"] != market:
            continue
        key = round(float(trial["market_price"]), 9)
        kept = by_price.get(key)
        if kept is None or bool(trial["model_converged"]) or not bool(kept["model_converged"]):
            by_price[key] = trial
    return list(by_price.values())


def _settled(trial: dict, price_floor, price_ceiling, tolerance, allow_backstop, accept_floor):
    """How one market's row of a joint trial is acceptable, or None."""
    if not (trial["market_active"] and trial["model_converged"] and trial["market_volume"] > 0):
        return None
    if trial["imbalance_ratio"] <= tolerance:
        return "CLEARED"
    if (
        allow_backstop
        and math.isclose(trial["market_price"], price_ceiling)
        and trial["signed_imbalance"] > 0
    ):
        return "CLEARED_WITH_BACKSTOP"
    if (
        accept_floor
        and math.isclose(trial["market_price"], price_floor)
        and trial["signed_imbalance"] < 0
    ):
        return "CLEARED_AT_FLOOR"
    return None


def clear_markets(
    checkpoint: bytes | ReusableYearModel,
    year: int | str,
    benchmarks: pd.DataFrame,
    tax_targets: pd.DataFrame,
    activity_units: dict[str, str],
    *,
    price_ceiling: float | dict[str, float],
    seed_prices: dict[str, float],
    imbalance_tolerance: float,
    price_floor: float | dict[str, float] = 0.0,
    price_tolerance: float = 0.01,
    max_iterations: int = 30,
    bank_available: dict[str, float] | None = None,
    offset_supply: dict | None = None,
    credit_use_limit: dict[str, float] | None = None,
    bank_min_price: dict[str, float] | None = None,
    allow_backstop: bool = False,
    accept_floor_surplus: bool = False,
    run_kwargs: dict | None = None,
    candidate_policy_paths=None,
    initial_trials: pd.DataFrame | None = None,
    max_new_trials: int | None = None,
    trial_callback=None,
) -> dict:
    """Search all market prices at once; accept only a trial in which every market settles.

    Each market moves its own price with the national search rule, using its own imbalance.
    """
    # Simplification: each market updates on its own gap; cross-market effects are ignored when choosing the next
    # price (they are fully present in every CIMS solve). Move to a Broyden/Jacobian update
    # if coupled markets stop converging.
    year = int(year)
    markets = sorted(set(tax_targets["market_id"]))
    if set(seed_prices) != set(markets):
        raise ValueError("seed_prices must give exactly one price per market_id")
    year_benchmarks = benchmarks[benchmarks["year"].eq(year) & benchmarks["market_active"]]
    unmatched = sorted(set(year_benchmarks["market_id"]) ^ set(markets))
    if unmatched:
        raise ValueError(
            f"Markets need both priced tax targets and benchmark accounts in {year}: {unmatched}"
        )
    # One ceiling (fund price) and floor per market; a number applies to every market.
    ceilings = {m: float(price_ceiling[m] if isinstance(price_ceiling, dict) else price_ceiling) for m in markets}
    floors = {m: float(price_floor[m] if isinstance(price_floor, dict) else price_floor) for m in markets}
    if not all(0 <= floors[m] < ceilings[m] for m in markets):
        raise ValueError("price_floor must be non-negative and below price_ceiling")
    bank_min_price = bank_min_price or {}
    bank_available = {market: float((bank_available or {}).get(market, 0.0)) for market in markets}
    offset_supply = {market: (offset_supply or {}).get(market) for market in markets}
    credit_use_limit = {market: float((credit_use_limit or {}).get(market, 1.0)) for market in markets}
    trials = [] if initial_trials is None else initial_trials.to_dict("records")
    trial_number = max((int(trial["trial"]) for trial in trials), default=0)
    new_trial_count = 0

    def finish(status, accepted=None, market=None, next_prices=None):
        frame = pd.DataFrame(trials)
        last = frame[frame["trial"].eq(trial_number)] if trials else frame
        return {
            "status": status,
            "cleared": accepted is not None,
            "year": year,
            "blocking_market": market,
            "market_prices": dict(accepted["market_price"]) if accepted else None,
            "market_statuses": (
                dict(zip(last["market_id"], last["market_status"])) if accepted else None
            ),
            "model": accepted["model"] if accepted else None,
            "accounts": accepted["accounts"] if accepted else None,
            "market_summary": accepted["market_summary"] if accepted else None,
            "market_id_summary": accepted["market_id_summary"] if accepted else None,
            "province_summary": accepted["province_summary"] if accepted else None,
            "sector_summary": accepted.get("sector_summary") if accepted else None,
            "next_prices": next_prices,
            "trials": frame,
        }

    for _ in range(max_iterations):
        last = {t["market_id"]: t for t in trials if t["trial"] == trial_number}
        prices, stages = {}, {}
        for market in markets:
            if market in last and last[market]["market_status"]:
                prices[market], stages[market] = last[market]["market_price"], "HOLD"
                continue
            history = _market_history(trials, market)
            while True:
                decision = _next_systematic_candidate(
                    history, seed_prices[market], floors[market], ceilings[market], price_tolerance
                )
                if decision.get("status") != "NON_MONOTONIC" or len(markets) == 1:
                    break
                # Another market's price moved this one's curve: trust the newest trials.
                history = sorted(history, key=lambda trial: trial["trial"])[1:]
            if "status" in decision:
                return finish(decision["status"], market=market)
            prices[market], stages[market] = float(decision["price"]), decision["stage"]
            recent = sorted(
                (t for t in trials if t["market_id"] == market), key=lambda t: t["trial"]
            )[-2:]
            if (
                decision["stage"] == "INTERPOLATION"
                and len(recent) == 2
                and all(t["stage"] == "INTERPOLATION" for t in recent)
                and recent[0]["signed_imbalance"] * recent[1]["signed_imbalance"] > 0
            ):
                # Two interpolations in a row on the same side: the curve is kinked (offset
                # supply) and interpolation creeps. Bisect so the bracket at least halves.
                low, high = decision["bracket"]
                prices[market], stages[market] = (low + high) / 2, "BISECTION"
        if max_new_trials is not None and new_trial_count >= max_new_trials:
            return finish("PAUSED_BETWEEN_CANDIDATES", next_prices=prices)

        started = time.perf_counter()
        result = obps_market.evaluate_candidate(
            checkpoint,
            prices,
            year,
            benchmarks,
            tax_targets,
            activity_units,
            strict=True,
            run_kwargs=run_kwargs,
            candidate_policy_paths=candidate_policy_paths,
        )
        trial_number += 1
        new_trial_count += 1
        converged = bool(result.get("model_converged", True))
        summary = result["market_id_summary"].set_index("market_id")
        if not summary["accounts_complete"].all():
            raise ValueError("Candidate market accounts are incomplete")
        rows = []
        for market in markets:
            active = market in summary.index and bool(summary.loc[market, "market_active"])
            bought = float(summary.loc[market, "credits_bought"]) if active else math.nan
            generated = (
                float(summary.loc[market, "surplus_credits_generated"]) if active else math.nan
            )
            position = market_position(
                bought if active else 0.0, generated if active else 0.0, bank_available[market],
                prices[market], ceilings[market], offsets_curve=offset_supply[market],
                use_limit=credit_use_limit[market], min_price=bank_min_price.get(market),
            )
            needed = position["needed"] if active else math.nan
            supply, fund_minimum = position["supply"], position["fund_minimum"]
            signed = needed - supply
            volume = max(needed, supply) if active else math.nan
            row = {
                "trial": trial_number,
                "market_id": market,
                "stage": stages[market],
                "year": year,
                "market_price": prices[market],
                "credits_bought": bought,
                "surplus_credits_generated": generated,
                "bank_available": bank_available[market],
                "bank_offered": position["bank_offered"],
                "offsets_available": position["offsets_available"],
                "fund_minimum": fund_minimum,
                "signed_imbalance": signed,
                "imbalance_ratio": abs(signed) / volume if active and volume > 0 else math.nan,
                "market_volume": volume,
                "market_active": active,
                "model_converged": converged,
                "credits_transacted": min(needed, supply) if active else math.nan,
                "model_iterations": result.get("timing", {}).get("model_iterations"),
                "total_seconds": time.perf_counter() - started,
            }
            status = _settled(
                row,
                floors[market],
                ceilings[market],
                imbalance_tolerance,
                allow_backstop,
                accept_floor_surplus,
            )
            row["market_status"] = status or ""
            backstop = status == "CLEARED_WITH_BACKSTOP"
            row["backstop_volume"] = (signed if backstop else 0.0) + fund_minimum
            row["backstop_payment"] = row["backstop_volume"] * ceilings[market]
            rows.append(row)
        accepted = all(row["market_status"] for row in rows)
        for row in rows:
            row["accepted"] = accepted
        trials.extend(rows)
        if trial_callback:
            trial_callback(pd.DataFrame(trials))
        if accepted:
            return finish("CLEARED", accepted=result)
        del result
        gc.collect()
    return finish("MAX_ITERATIONS")


def run_rolling_markets(
    checkpoint_path: str | Path,
    markets_path: str | Path,
    output_dir: str | Path,
    years: list[int] | None = None,
    imbalance_tolerance: float = 0.01,
    max_model_iterations: int = 20,
    market_share_relaxation: float = 0.3,
    price_relaxation: float = 1.0,
    price_floor: float = 0.0,
    allow_backstop: bool = True,
    max_new_market_trials: int | None = None,
    initial_market_price: float | None = None,
    seed_prices: dict[str, float] | None = None,
    retire_existing_hvac_steam: bool = True,
    banking: str = "fifo-5yr",
    terminal_bank: str = "report",
    benchmark_overrides_path: str | Path | None = None,
    coverage_shares_path: str | Path | None = None,
    electricity_rates_path: str | Path | None = None,
    offset_supply_path: str | Path | None = None,
    market_rules_path: str | Path | None = None,
    plant_groups_path: str | Path | None = None,
    initial_bank_path: str | Path | None = None,
    seed_run: str | Path | None = None,
    save_final_checkpoint: bool = False,
    price_mining: bool = False,
) -> pd.DataFrame:
    """Rolling five-year solve with one credit bank and one price per market (default settings).

    Re-running the same command reuses accepted years and continues a paused or interrupted
    year from its trials.csv. `seed_run`: a previous run folder whose accepted prices of the
    same year start each market's search (a starting point only; acceptance is unchanged, and
    the price can differ from a cold start within the imbalance tolerance). The last model year's
    checkpoint is not saved unless `save_final_checkpoint` (nothing reads it). `price_mining`: the Mining
    sector pays its market's price, as the other covered sectors, instead of the headline price.
    """
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    years = years or YEARS[YEARS.index(2020) + 1 :]
    _, input_problems = audit_local_obps_inputs()
    if not input_problems.empty:
        raise ValueError("OBPS input audit blocks rolling execution")
    market_map = load_market_map(markets_path)
    benchmarks = assign_markets(market_benchmarks(LOCAL_OBPS_PATH), market_map)
    if benchmark_overrides_path:
        benchmarks = apply_benchmark_overrides(benchmarks, benchmark_overrides_path)
    if coverage_shares_path:
        benchmarks = apply_coverage_shares(benchmarks, coverage_shares_path)
    if electricity_rates_path:
        benchmarks = apply_electricity_rates(benchmarks, electricity_rates_path)
    if plant_groups_path:
        benchmarks = apply_plant_groups(benchmarks, plant_groups_path)
    offsets_by_year = load_offset_supply(offset_supply_path) if offset_supply_path else {}
    rules_by_year = load_market_rules(market_rules_path) if market_rules_path else {}
    prices_by_year = load_market_prices(market_rules_path) if market_rules_path else {}
    activity_units = load_activity_units(MODEL_PATH, benchmarks["bench_node"])
    policy_paths = [
        HVAC_STEAM_CAP_PATH,
        *([HVAC_EXISTING_STEAM_PHASEOUT_PATH] if retire_existing_hvac_steam else []),
    ]
    settings = {
        "market_map_sha256": _file_sha256(Path(markets_path)),
        "market_search_method": "PER_MARKET_DIAGONAL_V1",
        "equilibrium_threshold": 0.05,
        "imbalance_tolerance": imbalance_tolerance,
        "max_model_iterations": max_model_iterations,
        "market_share_relaxation": market_share_relaxation,
        "price_relaxation": price_relaxation,
        "price_floor": price_floor,
        "allow_backstop": allow_backstop,
        "initial_market_price": initial_market_price,
        "retire_existing_hvac_steam": retire_existing_hvac_steam,
        "banking": banking,
        "terminal_bank": terminal_bank,
        "policy_sha256": [_file_sha256(path) for path in policy_paths],
    }
    inputs = {
        "benchmark_overrides": benchmark_overrides_path, "coverage_shares": coverage_shares_path,
        "electricity_rates": electricity_rates_path, "offset_supply": offset_supply_path,
        "market_rules": market_rules_path, "plant_groups": plant_groups_path,
        "initial_bank": initial_bank_path,
    }
    # Added only when used so earlier runs keep their configuration IDs.
    settings.update({f"{name}_sha256": _file_sha256(Path(path)) for name, path in inputs.items() if path})
    if offset_supply_path:
        settings["offset_curve"] = "CUMULATIVE_LINEAR_V1"
    headlines = {y: float(load_tax_targets(LOCAL_OBPS_PATH, y)["base_tax"].iloc[0]) for y in YEARS[5:]}
    if any(not math.isclose(headlines[y], value, rel_tol=1e-6) for y, value in SOURCE_HEADLINE.items()):
        # A rewritten tax path (rebase_tax_path) gets its own ID, so a folder of the old path is not continued.
        settings["headline_path"] = {str(y): round(value, 6) for y, value in headlines.items()}
    if price_mining:
        settings["price_mining"] = True
    configuration_id = _run_configuration_id(**settings)
    config_path = output_dir / "run_configuration.json"
    if not config_path.exists() and (output_dir / "run_status.csv").exists():
        raise ValueError(f"{output_dir} holds a national run; choose a new output folder")
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8"))["id"] != configuration_id:
            raise ValueError(f"{output_dir} holds a run with different settings or market map")
    else:
        config_path.write_text(
            json.dumps(
                {"id": configuration_id, "markets": str(markets_path), "settings": settings},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        market_map.to_csv(output_dir / "market_map.csv", index=False)

    statuses = []
    for prior_year in [year for year in YEARS if year < min(years)]:
        prior_status = output_dir / str(prior_year) / "status.json"
        if prior_status.exists():
            statuses.append(json.loads(prior_status.read_text(encoding="utf-8")))
    banks = {
        market: {int(vintage): float(quantity) for vintage, quantity in bank.items()}
        for market, bank in (statuses[-1]["bank_after"] if statuses else {}).items()
    }
    bank_min_prices = {}
    if initial_bank_path:
        start_banks, bank_min_prices = load_initial_bank(
            initial_bank_path, set(market_map["market_id"]), None if statuses else min(years), banking
        )
        if not statuses:
            # Credits saved before the first model year (a resumed run takes its bank from status.json).
            banks = start_banks
    carried_model = None

    for year in years:
        year_dir = output_dir / str(year)
        status_path = year_dir / "status.json"
        done = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        saved = done.get("checkpoint")
        if done.get("cleared") and (Path(saved).exists() if saved else year == YEARS[-1]):
            # Accepted before: reuse it (bank, prices, checkpoint) instead of solving it again.
            statuses.append(done)
            banks = {m: {int(v): float(q) for v, q in b.items()} for m, b in done["bank_after"].items()}
            checkpoint_path, carried_model = (Path(saved) if saved else checkpoint_path), None
            continue
        targets = assign_markets(
            load_tax_targets(LOCAL_OBPS_PATH, year, exclude_node_suffixes=None if price_mining else (".Mining",)),
            market_map,
        )
        headline = pd.to_numeric(targets["base_tax"], errors="raise").unique()
        if len(headline) != 1:
            raise ValueError(f"Expected one headline price for {year}; got {sorted(headline)}")
        ceiling = float(headline[0])
        markets = sorted(set(targets["market_id"]))
        # First year: per-market seeds (e.g. an accounting estimate) save trials; later years
        # start from the previous accepted prices. Seeds change the search path, not the answer.
        prior_prices = dict(statuses[-1]["market_prices"]) if statuses else dict(seed_prices or {})
        reference = Path(seed_run or "") / str(year) / "status.json"
        reference = json.loads(reference.read_text(encoding="utf-8")) if seed_run and reference.exists() else {}
        if reference.get("cleared"):
            # A previous run's accepted prices for this year: usually a closer start than last year's.
            prior_prices.update(reference["market_prices"])
        unknown = sorted(set(seed_prices or {}) - set(markets))
        if unknown:
            raise ValueError(f"Seed prices name markets that do not exist: {unknown}")
        default_seed = ceiling if initial_market_price is None else initial_market_price
        # Own fund price (ceiling) and floor where the market rules give them, e.g. Alberta's
        # TIER price under the Canada-Alberta agreement; otherwise the headline ceiling.
        own = prices_by_year.get(year, {})
        market_ceilings = {
            m: min(ceiling, own[m][0]) if m in own and not math.isnan(own[m][0]) else ceiling
            for m in markets
        }
        market_floors = {
            m: max(price_floor, own[m][1]) if m in own and not math.isnan(own[m][1]) else price_floor
            for m in markets
        }
        seeds = {
            market: min(max(float(prior_prices.get(market, default_seed)), market_floors[market]), market_ceilings[market])
            for market in markets
        }
        year_dir.mkdir(parents=True, exist_ok=True)
        trials_path = year_dir / "trials.csv"
        initial_trials = (
            pd.read_csv(trials_path).fillna({"market_status": ""})
            if trials_path.exists()
            else None
        )
        if carried_model is None:
            checkpoint_bytes = checkpoint_path.read_bytes()
            input_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
            expected = statuses[-1].get("checkpoint_sha256") if statuses else None
            if expected and statuses[-1].get("checkpoint") == str(checkpoint_path) and input_sha256 != expected:
                raise ValueError(f"{checkpoint_path} does not match the hash in its status file")
        else:
            checkpoint_bytes, input_sha256 = None, statuses[-1]["checkpoint_sha256"]
        year_model = ReusableYearModel(
            checkpoint_bytes if carried_model is None else carried_model, year
        )
        del checkpoint_bytes
        carried_model = None
        bank_available = {
            market: sum(usable_bank(banks.get(market, {}), year, banking).values()) for market in markets
        }
        result = clear_markets(
            year_model,
            year,
            benchmarks,
            targets,
            activity_units,
            price_ceiling=market_ceilings,
            price_floor=market_floors,
            bank_min_price=bank_min_prices,
            seed_prices=seeds,
            imbalance_tolerance=imbalance_tolerance,
            bank_available=bank_available,
            offset_supply=offsets_by_year.get(year, {}),
            credit_use_limit=rules_by_year.get(year, {}),
            allow_backstop=allow_backstop,
            accept_floor_surplus=True,
            initial_trials=initial_trials,
            max_new_trials=max_new_market_trials,
            candidate_policy_paths=policy_paths,
            trial_callback=lambda trials: trials.to_csv(trials_path, index=False),
            run_kwargs={
                "equilibrium_threshold": 0.05,
                "max_iterations": max_model_iterations,
                "market_share_relaxation": market_share_relaxation,
                "price_relaxation": price_relaxation,
            },
        )
        result["trials"].to_csv(trials_path, index=False)
        status = {
            "year": year,
            "status": result["status"],
            "cleared": result["cleared"],
            "blocking_market": result["blocking_market"],
            "market_prices": result["market_prices"],
            "market_statuses": result["market_statuses"],
            "next_prices": result["next_prices"],
            "headline_price_ceiling": ceiling,
            "market_ceilings": market_ceilings,
            "market_floors": market_floors,
            "seed_prices": seeds,
            "seed_run": str(seed_run) if seed_run else None,
            "trial_count": int(result["trials"]["trial"].max()) if len(result["trials"]) else 0,
            "run_configuration_id": configuration_id,
            "input_checkpoint_sha256": input_sha256,
        }
        if result["cleared"]:
            summary = result["market_id_summary"].set_index("market_id")
            status["bank_before"] = {m: {str(v): q for v, q in b.items()} for m, b in banks.items()}
            ledgers = {}
            for market in markets:
                generated = float(summary.loc[market, "surplus_credits_generated"])
                position = market_position(
                    float(summary.loc[market, "credits_bought"]), generated, bank_available[market],
                    float(result["market_prices"][market]), market_ceilings[market],
                    offsets_curve=offsets_by_year.get(year, {}).get(market),
                    use_limit=rules_by_year.get(year, {}).get(market, 1.0),
                    min_price=bank_min_prices.get(market),
                )
                ledger = settle_bank(
                    banks.get(market, {}), year, banking, position["needed"], generated,
                    next_year=year + 5 if year < YEARS[-1] else None, terminal_bank=terminal_bank,
                    bank_release=position["bank_offered"],
                )
                # Offsets cover what the bank and own credits could not; the fund takes the rest,
                # plus the share of the obligation that the credit-use limit sends to it.
                ledger["offsets_used"] = min(position["offsets_available"], ledger["residual_excess_demand"])
                ledger["fund_minimum"] = position["fund_minimum"]
                ledger["residual_excess_demand"] += ledger["fund_minimum"] - ledger["offsets_used"]
                ledgers[market] = ledger
            banks = {market: ledger["bank_after"] for market, ledger in ledgers.items()}
            status["bank_after"] = {m: {str(v): q for v, q in b.items()} for m, b in banks.items()}
            status["market_ledgers"] = {
                market: {key: value for key, value in ledger.items() if key != "bank_after"}
                for market, ledger in ledgers.items()
            }
            result["accounts"].to_csv(year_dir / "credits_node_year.csv", index=False)
            result["market_summary"].to_csv(year_dir / "market_summary.csv", index=False)
            result["market_id_summary"].to_csv(year_dir / "market_id_summary.csv", index=False)
            result["province_summary"].to_csv(year_dir / "province_summary.csv", index=False)
            result["sector_summary"].to_csv(year_dir / "sector_summary.csv", index=False)
            if year < YEARS[-1] or save_final_checkpoint:  # nothing starts from the last year
                accepted_path = output_dir / f"checkpoint_{year}_{configuration_id}.pkl"
                temporary_path = accepted_path.with_suffix(".tmp.pkl")
                _compact_checkpoint_model(result["model"]).save_model(
                    str(temporary_path), save_changes=False
                )
                temporary_path.replace(accepted_path)
                status["checkpoint"] = str(accepted_path)
                status["checkpoint_sha256"] = _file_sha256(accepted_path)
                checkpoint_path = accepted_path
            carried_model = result["model"]
        statuses.append(status)
        (year_dir / "status.json").write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        pd.DataFrame(statuses).to_csv(output_dir / "run_status.csv", index=False)
        del result, year_model
        gc.collect()
        if not status["cleared"]:
            break
    return pd.DataFrame(statuses)


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        # Same reason as CIMS.obps_baseline: string-hash order moves results by about 2e-5.
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        sys.exit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=env))
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    # @file reads arguments from a scenario file (data/obps_scenarios): any number per line, # comments.
    parser.convert_arg_line_to_args = lambda line: [] if line.lstrip().startswith("#") else line.split()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--markets", required=True, help="prov,sector,market_id CSV")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--start-year", type=int, choices=YEARS[5:], default=YEARS[5])
    parser.add_argument("--stop-year", type=int, choices=YEARS[5:], default=YEARS[-1])
    parser.add_argument("--max-model-iterations", type=int, default=20)
    parser.add_argument("--market-share-relaxation", type=float, default=0.3)
    parser.add_argument("--price-relaxation", type=float, default=1.0)
    parser.add_argument("--price-floor", type=float, default=0.0)
    parser.add_argument("--initial-market-price", type=float)
    parser.add_argument(
        "--seed-prices", default="", help="first-year seeds per market, e.g. AB_TIER=40,FED_OBPS=7.5"
    )
    parser.add_argument("--imbalance-tolerance", type=float, default=0.01)
    parser.add_argument("--max-new-market-trials", type=int)
    parser.add_argument("--allow-backstop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--retire-existing-hvac-steam", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--banking", choices=BANKING_MODES, default="fifo-5yr")
    parser.add_argument("--terminal-bank", choices=TERMINAL_BANK_MODES, default="report")
    parser.add_argument(
        "--benchmark-overrides", help="bench_node_suffix,year,scale CSV for what-if accounting"
    )
    parser.add_argument(
        "--coverage-shares", help="prov,bench_node_part,coverage_share CSV (share in covered facilities)"
    )
    parser.add_argument(
        "--electricity-rates", help="prov,year,rate[,scope] CSV: one electricity benchmark (scope all or fossil)"
    )
    parser.add_argument(
        "--offsets", help="market_id,year,offsets[,price] CSV of offset credits available"
    )
    parser.add_argument(
        "--plant-groups", help="prov,bench_node_part,spread CSV: two plant groups per account"
    )
    parser.add_argument(
        "--initial-bank", help="market_id,vintage,credits CSV: credits saved before the first year"
    )
    parser.add_argument(
        "--seed-run", help="previous run folder: its accepted prices start each year's search"
    )
    parser.add_argument(
        "--save-final-checkpoint", action=argparse.BooleanOptionalAction, default=False,
        help="also save the model of the last year (2050); nothing reads it by default",
    )
    parser.add_argument(
        "--market-rules", help="market_id,year,credit_use_limit CSV (share of obligation)"
    )
    parser.add_argument(
        "--price-mining", action=argparse.BooleanOptionalAction, default=False,
        help="Mining pays its market's price instead of the headline price",
    )
    arguments = parser.parse_args()
    print(
        run_rolling_markets(
            arguments.checkpoint,
            arguments.markets,
            arguments.output_dir,
            years=[y for y in YEARS if arguments.start_year <= y <= arguments.stop_year],
            imbalance_tolerance=arguments.imbalance_tolerance,
            max_model_iterations=arguments.max_model_iterations,
            market_share_relaxation=arguments.market_share_relaxation,
            price_relaxation=arguments.price_relaxation,
            price_floor=arguments.price_floor,
            allow_backstop=arguments.allow_backstop,
            max_new_market_trials=arguments.max_new_market_trials,
            initial_market_price=arguments.initial_market_price,
            seed_prices={
                market.strip(): float(price)
                for market, price in (pair.split("=") for pair in arguments.seed_prices.split(",") if pair)
            },
            retire_existing_hvac_steam=arguments.retire_existing_hvac_steam,
            banking=arguments.banking,
            terminal_bank=arguments.terminal_bank,
            benchmark_overrides_path=arguments.benchmark_overrides,
            coverage_shares_path=arguments.coverage_shares,
            electricity_rates_path=arguments.electricity_rates,
            offset_supply_path=arguments.offsets,
            market_rules_path=arguments.market_rules,
            plant_groups_path=arguments.plant_groups,
            initial_bank_path=arguments.initial_bank,
            seed_run=arguments.seed_run,
            save_final_checkpoint=arguments.save_final_checkpoint,
            price_mining=arguments.price_mining,
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
