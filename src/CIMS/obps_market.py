"""Evaluate one OBPS market-price candidate from immutable checkpoint bytes."""

from __future__ import annotations

import gc
import json
import math
import pickle
import time
from numbers import Number
from pathlib import Path
from typing import Iterable

import networkx as nx
import pandas as pd

from CIMS.obps import (
    ELECTRICITY_NODE_SUFFIXES,
    calculate_credit_accounts,
    summarize_credit_accounts,
)
from CIMS.utils.graph import traversals
from CIMS.utils.parameter import list as PARAM


TAX_TARGET_COLUMNS = ["bench_node", "prov", "context", "sub_context"]
ELECTRICITY_TECH_BENCHMARKS = {
    "Thermal Coal": 0.51,
    "Coal CCS": 0.51,
    "Heavy Fuel Oil": 0.55,
    "Natural Gas SC": 0.37,
    "Natural Gas CC": 0.37,
    "Natural Gas CC CCS": 0.37,
}
ELECTRICITY_TECH_FUELS = {
    "Thermal Coal": "coal", "Coal CCS": "coal", "Heavy Fuel Oil": "oil",
    "Natural Gas SC": "gas", "Natural Gas CC": "gas", "Natural Gas CC CCS": "gas",
}
HVAC_STEAM_CAP_PARAMETERS = {
    PARAM.market_share_new_max,
    PARAM.retrofit_new_max,
    PARAM.retrofit_existing_min,  # retirement of existing HVAC steam (2045, 2050)
}


def apply_candidate_policy_files(
    model,
    year: int | str,
    policy_paths: Iterable[str | Path] | None,
) -> int:
    """Apply audited, year-specific technology caps to a restored checkpoint."""
    year = str(year)
    applied = 0
    for policy_path in policy_paths or ():
        frame = pd.read_csv(policy_path)
        required = {"Branch", "Technology", "Parameter", "Year", "Value"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(
                f"Candidate policy {policy_path} is missing columns: {', '.join(missing)}"
            )
        selected = frame[pd.to_numeric(frame["Year"], errors="coerce").eq(int(year))]
        for row in selected.itertuples(index=False):
            node = str(row.Branch)
            technology = str(row.Technology)
            parameter = str(row.Parameter).strip().casefold()
            value = float(row.Value)
            if parameter not in HVAC_STEAM_CAP_PARAMETERS:
                raise ValueError(f"Unsupported candidate policy parameter: {parameter}")
            if node not in model.graph:
                raise ValueError(f"Candidate policy node is absent from checkpoint: {node}")
            technologies = model.graph.nodes[node][year].get(PARAM.technologies, {})
            if technology not in technologies:
                raise ValueError(
                    f"Candidate policy technology is absent from checkpoint: "
                    f"{node} / {technology}"
                )
            technology_data = technologies[technology]
            if parameter in technology_data:
                model.set_param(
                    value,
                    parameter,
                    node,
                    year,
                    tech=technology,
                    save=False,
                )
            elif not model.create_param(
                value,
                parameter,
                node,
                year,
                tech=technology,
                param_source="model",
            ):
                raise ValueError(
                    f"Failed to create candidate policy at "
                    f"{node} / {technology} / {parameter}"
                )
            actual = model.get_param(parameter, node, year, tech=technology)
            if not math.isclose(float(actual), value, rel_tol=0, abs_tol=1e-12):
                raise ValueError(
                    f"Failed to apply candidate policy at {node} / {technology} / {parameter}"
                )
            applied += 1
    return applied


def load_tax_targets(
    bench_dir: str | Path,
    year: int | str,
    provinces: Iterable[str] | None = None,
    exclude_node_suffixes: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Load the direct OBPS tax records that a candidate price will replace."""
    frames = []
    for path in sorted(Path(bench_dir).glob("*.csv")):
        if not path.name.casefold().startswith("ref_obps_fed_"):
            continue
        frame = pd.read_csv(
            path,
            usecols=[
                "Branch",
                "Region",
                "Parameter",
                "Context",
                "Sub_Context",
                "Unit",
                "Year",
                "Value",
            ],
            low_memory=False,
        )
        frame["Parameter"] = frame["Parameter"].astype("string").str.strip().str.casefold()
        frames.append(frame[frame["Parameter"].eq("tax")])
    if not frames:
        raise ValueError(f"No Ref_OBPS_Fed tax rows found in {bench_dir}")

    targets = pd.concat(frames, ignore_index=True).rename(
        columns={
            "Branch": "bench_node",
            "Region": "prov",
            "Context": "context",
            "Sub_Context": "sub_context",
            "Unit": "tax_unit",
            "Value": "base_tax",
        }
    )
    targets["year"] = pd.to_numeric(targets["Year"], errors="coerce")
    targets = targets[targets["year"].eq(int(year))].copy()
    targets["prov"] = targets["prov"].astype("string").str.strip().str.upper()
    if provinces:
        selected = {province.strip().upper() for province in provinces}
        targets = targets[targets["prov"].isin(selected)]
    if exclude_node_suffixes:
        targets = targets[
            ~targets["bench_node"].str.endswith(tuple(exclude_node_suffixes))
        ]
    if targets.empty:
        raise ValueError(f"No OBPS tax targets remained for {year}")

    keys = TAX_TARGET_COLUMNS
    conflicts = targets.groupby(keys, dropna=False)["base_tax"].nunique(dropna=False).gt(1)
    if conflicts.any():
        raise ValueError("Conflicting duplicate OBPS tax targets")
    return targets[
        keys + ["year", "base_tax", "tax_unit"]
    ].drop_duplicates(keys).reset_index(drop=True)


def apply_candidate_tax(model, market_price: float, year: int | str, tax_targets: pd.DataFrame):
    """Set direct tax records and rebuild inherited taxes for one model year."""
    market_price = float(market_price)
    if not math.isfinite(market_price) or market_price < 0:
        raise ValueError("market_price must be a finite non-negative number")
    missing_columns = sorted(set(TAX_TARGET_COLUMNS) - set(tax_targets.columns))
    if missing_columns:
        raise ValueError(f"tax_targets is missing columns: {', '.join(missing_columns)}")

    year = str(year)
    if "year" in tax_targets:
        target_years = set(
            pd.to_numeric(tax_targets["year"], errors="coerce").dropna().astype(int)
        )
        if target_years != {int(year)}:
            raise ValueError(
                f"tax_targets must contain only candidate year {year}; got "
                f"{sorted(target_years)}"
            )
    targets = tax_targets[TAX_TARGET_COLUMNS].drop_duplicates().copy()
    if targets.empty:
        raise ValueError("tax_targets must contain at least one direct tax record")
    missing_nodes = sorted(set(targets["bench_node"]) - set(model.graph.nodes))
    if missing_nodes:
        raise ValueError(
            f"{len(missing_nodes)} tax target nodes are absent from the checkpoint: "
            + "; ".join(missing_nodes[:5])
        )

    for target in targets.itertuples(index=False):
        try:
            direct_tax = model.graph.nodes[target.bench_node][year][PARAM.tax][target.context][
                target.sub_context
            ]
        except KeyError as error:
            raise ValueError(
                f"Direct tax target is absent from the checkpoint at {target.bench_node} / "
                f"{target.context} / {target.sub_context}"
            ) from error
        if direct_tax[PARAM.param_source] in {"default", "inheritance"}:
            raise ValueError(
                f"Tax target is not direct in the checkpoint at {target.bench_node} / "
                f"{target.context} / {target.sub_context}"
            )
        model.set_param(
            market_price,
            PARAM.tax,
            target.bench_node,
            year,
            context=target.context,
            sub_context=target.sub_context,
            save=False,
        )
        actual = model.get_param(
            PARAM.tax,
            target.bench_node,
            year,
            context=target.context,
            sub_context=target.sub_context,
        )
        if actual != market_price:
            raise ValueError(
                f"Failed to set tax at {target.bench_node} / "
                f"{target.context} / {target.sub_context}"
            )

    traversals.top_down_traversal(model.graph, model._init_tax_emissions, year)
    targets["market_price"] = market_price
    return targets


def _next_unsolved_year(model) -> str:
    years = [str(year) for year in model.years]
    last_solved = getattr(model, "last_solved_year", None)
    if model.status != "Run paused" or last_solved is None:
        raise ValueError("Candidate evaluation requires a paused checkpoint")
    last_solved = str(last_solved)
    if last_solved not in years or years.index(last_solved) + 1 >= len(years):
        raise ValueError("Checkpoint does not have a valid next model year")
    return years[years.index(last_solved) + 1]


# Build-time objects that a one-year solve never writes. Every other attribute is run state.
_STATIC_MODEL_ATTRIBUTES = frozenset(
    {
        "graph",
        "_model_reader",
        "_scenario_reader",
        "validator",
        "node_dfs",
        "tech_dfs",
        "scenario_node_dfs",
        "scenario_tech_dfs",
    }
)


def load_checkpoint_frozen(data: bytes):
    """Unpickle a checkpoint with the cyclic GC paused, then freeze it out of later GC passes.

    A national checkpoint holds hundreds of millions of objects. Each full GC pass walks all
    of them, which on a machine with less RAM than the model forces the whole model through
    the page file. Results are unchanged; only collection work is skipped.
    """
    gc.disable()
    try:
        model = pickle.loads(data)
    finally:
        gc.enable()
    gc.freeze()
    return model


class ReusableYearModel:
    """One restored checkpoint reused for every candidate price of one year.

    Solving year Y writes only year Y of each node plus small run attributes, so
    restoring those is equivalent to a fresh unpickle of the whole checkpoint and
    replaces a multi-GB restore per candidate with a year-slice restore.
    """

    def __init__(self, checkpoint, year: int | str):
        if isinstance(checkpoint, (bytes, bytearray)):
            checkpoint = load_checkpoint_frozen(checkpoint)
        self.model = checkpoint
        self.year = str(year)
        if _next_unsolved_year(self.model) != self.year:
            raise ValueError(
                f"Checkpoint's next unsolved year is {_next_unsolved_year(self.model)}, "
                f"not {self.year}"
            )
        self._snapshot = pickle.dumps(self._state(), protocol=pickle.HIGHEST_PROTOCOL)
        self._used = False

    def _state(self):
        year_data = {node: data[self.year] for node, data in self.model.graph.nodes(data=True)}
        attributes = {
            key: value
            for key, value in vars(self.model).items()
            if key not in _STATIC_MODEL_ATTRIBUTES
        }
        return year_data, attributes

    def fresh(self):
        """Return the model in the exact state it had before any candidate was solved."""
        if self._used:
            year_data, attributes = load_checkpoint_frozen(self._snapshot)
            for node, data in self.model.graph.nodes(data=True):
                data[self.year] = year_data[node]
            for key in [
                key
                for key in vars(self.model)
                if key not in _STATIC_MODEL_ATTRIBUTES and key not in attributes
            ]:
                delattr(self.model, key)
            vars(self.model).update(attributes)
        self._used = True
        return self.model


def _total(value):
    if value is None:
        return None
    if isinstance(value, Number):
        return float(value)
    for method in ("sum_provided_by_total", "sum_emissions_by_total"):
        if hasattr(value, method):
            return float(getattr(value, method)())
    raise TypeError(f"Unsupported model result type: {type(value).__name__}")


def _electricity_allocated_permits(
    model, node: str, year: str, activity: float, fossil_rate: float | None = None,
    fuel_rates: dict[str, float] | None = None,
) -> float:
    """Allocate electricity permits by solved technology output share.

    fossil_rate replaces the benchmark of every fossil technology (Ontario EPS Method B:
    one standard per GWh from fossil fuels, nothing for non-fossil generation).
    fuel_rates replaces it per fuel ({"coal": t/MWh, "oil": ..., "gas": ...}; provincial
    standards in SK, NB and NS); a fuel not named keeps its technology benchmark.
    """
    if math.isclose(activity, 0.0, rel_tol=0, abs_tol=1e-12):
        return 0.0
    technologies = model.graph.nodes[node][year].get(PARAM.technologies, {})
    if not technologies:
        raise ValueError(f"Electricity benchmark node has no technologies: {node}")
    weighted_benchmark = 0.0
    share_total = 0.0
    for technology in technologies:
        share = float(model.get_param(PARAM.market_share_total, node, year, tech=technology))
        if not math.isfinite(share) or share < -1e-9:
            raise ValueError(f"Invalid market share for {node} / {technology}: {share}")
        # Solver rounding can leave about -1e-18 on a retired technology (SK coal, 2030).
        share = max(share, 0.0)
        share_total += share
        benchmark = ELECTRICITY_TECH_BENCHMARKS.get(technology, 0.0)
        if fossil_rate is not None and technology in ELECTRICITY_TECH_BENCHMARKS:
            benchmark = fossil_rate
        elif fuel_rates and ELECTRICITY_TECH_FUELS.get(technology) in fuel_rates:
            benchmark = fuel_rates[ELECTRICITY_TECH_FUELS[technology]]
        weighted_benchmark += share * benchmark
    if not math.isclose(share_total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Electricity technology shares sum to {share_total} at {node}")
    return activity * weighted_benchmark


def _structural_graph(model) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.add_nodes_from(model.graph.nodes)
    graph.add_edges_from(
        (parent, child)
        for parent, child, data in model.graph.edges(data=True)
        if "structural" in (data.get(PARAM.edge_type) or ())
    )
    return graph


def _covered_facility_emissions(value, model, structural_scope: set[str]) -> dict:
    """Return attributable facility Process/Combustion emissions and source counts."""
    if value is None:
        return {"actual_emissions": 0.0, "process_emissions": 0.0, "source_keys": 0, "included_source_keys": 0}
    if isinstance(value, Number):
        return {
            "actual_emissions": float(value),
            "process_emissions": 0.0,
            "source_keys": int(value != 0),
            "included_source_keys": int(value != 0),
        }
    if not hasattr(value, "emissions"):
        raise TypeError(f"Unsupported emissions result type: {type(value).__name__}")
    total = 0.0
    process = 0.0
    included_sources = set()
    for source, ghgs in value.emissions.items():
        external_node = source in model.graph and source not in structural_scope
        external_electricity = external_node and ".Electricity" in source
        for ghg, emission_types in ghgs.items():
            if str(ghg).upper() not in {"CO2", "CH4", "N2O"}:
                continue
            for emission_type, amount in emission_types.items():
                normalized_type = str(emission_type).casefold()
                if normalized_type not in {"combustion", "process"}:
                    continue
                if external_electricity:
                    continue
                if normalized_type == "process" and external_node:
                    continue
                year_value = float(amount[PARAM.year_value])
                total += year_value
                if normalized_type == "process":
                    process += year_value
                if year_value != 0:
                    included_sources.add(source)
    return {
        "actual_emissions": total,
        "process_emissions": process,
        "source_keys": len(value.emissions),
        "included_source_keys": len(included_sources),
    }


def _facility_emissions_by_account(model, year: str, benchmark_nodes):
    """Group nested benchmark outputs and count each facility's emissions once."""
    structural_graph = _structural_graph(model)
    benchmark_nodes = tuple(dict.fromkeys(benchmark_nodes))
    missing = sorted(set(benchmark_nodes) - set(structural_graph))
    if missing:
        raise ValueError(
            f"{len(missing)} benchmark nodes are absent from the solved graph: "
            + "; ".join(missing[:5])
        )

    benchmark_set = set(benchmark_nodes)
    root_by_node = {}
    for node in benchmark_nodes:
        candidates = (nx.ancestors(structural_graph, node) | {node}) & benchmark_set
        roots = [
            candidate
            for candidate in candidates
            if not ((nx.ancestors(structural_graph, candidate) | {candidate}) & candidates)
            - {candidate}
        ]
        if len(roots) != 1:
            raise ValueError(
                f"Benchmark node does not have one structural facility root: {node}"
            )
        root_by_node[node] = roots[0]

    results = {}
    for root in sorted(set(root_by_node.values())):
        structural_scope = nx.descendants(structural_graph, root) | {root}
        boundary = _covered_facility_emissions(
            model.get_param(PARAM.emissions_total_cumul_net, root, year),
            model,
            structural_scope,
        )
        members = sorted(node for node, account in root_by_node.items() if account == root)
        results[root] = {
            **boundary,
            "facility_benchmark_nodes": len(members),
            "facility_benchmark_node_list": " | ".join(members),
            "structural_boundary_nodes": len(structural_scope),
        }
    return results, root_by_node


def model_year_accounts(
    model,
    year: int | str,
    benchmarks: pd.DataFrame,
    activity_units: dict[str, str],
) -> pd.DataFrame:
    """Calculate node accounts directly from a solved in-memory model year."""
    year = int(year)
    selected = benchmarks[benchmarks["year"].eq(year)].copy()
    if selected.empty:
        raise ValueError(f"No benchmark rows were supplied for {year}")

    facility_emissions, facility_root = _facility_emissions_by_account(
        model, str(year), selected["bench_node"].unique()
    )
    activity_rows = []
    emissions_rows = []
    for node in selected["bench_node"].unique():
        if node not in model.graph:
            continue
        activity = _total(model.get_param(PARAM.provided_quantities, node, str(year)))
        if activity is not None:
            allocated_override = None
            allocation_method = None
            if node.endswith(ELECTRICITY_NODE_SUFFIXES):
                uniform_rate = (
                    selected.loc[selected["bench_node"].eq(node), "electricity_rate"].iloc[0]
                    if "electricity_rate" in selected
                    else math.nan
                )
                scope = (
                    selected.loc[selected["bench_node"].eq(node), "electricity_rate_scope"].iloc[0]
                    if "electricity_rate_scope" in selected
                    else "all"
                )
                fuel_rates = (
                    selected.loc[selected["bench_node"].eq(node), "electricity_fuel_rates"].iloc[0]
                    if "electricity_fuel_rates" in selected
                    else None
                )
                if isinstance(fuel_rates, dict) and fuel_rates:
                    allocated_override = _electricity_allocated_permits(
                        model, node, str(year), activity, fuel_rates=fuel_rates
                    )
                    allocation_method = "ELECTRICITY_FUEL_STANDARDS"
                elif pd.notna(uniform_rate) and scope == "fossil":
                    allocated_override = _electricity_allocated_permits(
                        model, node, str(year), activity, fossil_rate=float(uniform_rate)
                    )
                    allocation_method = "ELECTRICITY_RATE_FOSSIL_GENERATION"
                elif pd.notna(uniform_rate):
                    # One rate for every MWh generated, renewables included (TIER electricity
                    # benchmark; renewable plants that opt in earn credits against it).
                    allocated_override = activity * float(uniform_rate)
                    allocation_method = "ELECTRICITY_UNIFORM_RATE_ALL_GENERATION"
                else:
                    allocated_override = _electricity_allocated_permits(
                        model, node, str(year), activity
                    )
                    allocation_method = "ELECTRICITY_TECHNOLOGY_OUTPUT_SHARE"
            activity_rows.append(
                (
                    node,
                    year,
                    activity,
                    activity_units.get(node),
                    allocated_override,
                    allocation_method,
                )
            )
        emissions_rows.append(
            (
                node,
                year,
                0.0,
                "tCO2e",
                "ALLOCATION_COMPONENT_ONLY",
            )
        )

    activity = pd.DataFrame(
        activity_rows,
        columns=[
            "bench_node",
            "year",
            "activity",
            "activity_unit_raw",
            "allocated_permits_override",
            "allocation_method_override",
        ],
    )
    emissions = pd.DataFrame(
        emissions_rows,
        columns=[
            "bench_node",
            "year",
            "actual_emissions",
            "emissions_unit",
            "actual_emissions_method",
        ],
    )
    components = calculate_credit_accounts(selected, activity, emissions)
    components["facility_account"] = components["bench_node"].map(facility_root)

    facilities = []
    for root, boundary in facility_emissions.items():
        grouped = components[components["facility_account"].eq(root)]
        root_rows = grouped[grouped["bench_node"].eq(root)]
        if len(root_rows) != 1:
            raise ValueError(f"Facility root is not represented exactly once: {root}")
        account = root_rows.iloc[0].copy()
        statuses = sorted(set(grouped.loc[grouped["account_status"].ne("OK"), "account_status"]))
        account["account_status"] = "OK" if not statuses else " | ".join(statuses)
        account["allocated_permits"] = grouped["allocated_permits"].sum(min_count=1)
        account["actual_emissions_raw"] = boundary["actual_emissions"]
        account["actual_emissions"] = max(float(boundary["actual_emissions"]), 0.0)
        # Process part, for rules with a separate process stringency (Ontario EPS).
        account["process_emissions"] = boundary["process_emissions"]
        account["actual_emissions_method"] = (
            "ATTRIBUTED_PROCESS_COMBUSTION_ONCE_FLOORED_AT_ZERO_"
            "EXCLUDES_EXTERNAL_ELECTRICITY_PROCESS"
        )
        account["facility_account"] = root
        account["facility_benchmark_nodes"] = boundary["facility_benchmark_nodes"]
        account["facility_benchmark_node_list"] = boundary[
            "facility_benchmark_node_list"
        ]
        account["structural_boundary_nodes"] = boundary["structural_boundary_nodes"]
        account["emissions_source_keys"] = boundary["source_keys"]
        account["included_emissions_source_keys"] = boundary["included_source_keys"]
        if boundary["facility_benchmark_nodes"] > 1:
            account["allocation_method"] = "FACILITY_SUM_OF_NODE_ALLOCATIONS"
            account["effective_benchmark_intensity"] = math.nan
        complete = account["account_status"] == "OK"
        net = (
            float(account["actual_emissions"]) - float(account["allocated_permits"])
            if complete
            else math.nan
        )
        account["net_emissions_minus_allocated_permits"] = net
        account["credits_bought"] = max(net, 0.0) if complete else math.nan
        account["surplus_credits_generated"] = max(-net, 0.0) if complete else math.nan
        account["credits_sold"] = account["surplus_credits_generated"]
        facilities.append(account)
    accounts = pd.DataFrame(facilities).reset_index(drop=True)
    if "coverage_share" in accounts:
        accounts = apply_coverage_share(accounts)
    if "plant_spread" in accounts:
        accounts = apply_plant_spread(accounts)
    return accounts


def apply_plant_spread(accounts: pd.DataFrame) -> pd.DataFrame:
    """Split each account into two equal plant groups at (1 - d) and (1 + d) x its intensity.

    `plant_spread` d (from the benchmark frame) keeps emissions, permits and the net position,
    but the cleaner half earns credits and the dirtier half buys more, as real plants do.
    """
    # Simplification: two equal halves with one spread per account. Facility data would give the real split.
    spread = pd.to_numeric(accounts["plant_spread"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
    return _count_credits(accounts.copy(), spread)


def _count_credits(accounts: pd.DataFrame, spread) -> pd.DataFrame:
    """Credits bought and generated from emissions and permits, per plant half when spread > 0.

    With spread 0 both halves are equal, so bought = max(net, 0) and generated = max(-net, 0).
    """
    emissions, permits = accounts["actual_emissions"], accounts["allocated_permits"]
    low = 0.5 * ((1.0 - spread) * emissions - permits)
    high = 0.5 * ((1.0 + spread) * emissions - permits)
    complete = accounts["account_status"].eq("OK")
    accounts["credits_bought"] = (low.clip(lower=0.0) + high.clip(lower=0.0)).where(complete)
    accounts["surplus_credits_generated"] = ((-low).clip(lower=0.0) + (-high).clip(lower=0.0)).where(complete)
    accounts["credits_sold"] = accounts["surplus_credits_generated"]
    return accounts


def apply_coverage_share(accounts: pd.DataFrame) -> pd.DataFrame:
    """Keep only the share of each account that sits in OBPS-covered facilities.

    `coverage_share` (0-1, from the benchmark frame) scales emissions and permits alike,
    so a node's credit position shrinks without changing its intensity.
    """
    share = pd.to_numeric(accounts["coverage_share"], errors="coerce").fillna(1.0).clip(0.0, 1.0)
    accounts = accounts.copy()
    for column in ("actual_emissions", "allocated_permits", "process_emissions"):
        if column in accounts:
            accounts[column] = accounts[column] * share
    net = accounts["actual_emissions"] - accounts["allocated_permits"]
    accounts["net_emissions_minus_allocated_permits"] = net.where(accounts["account_status"].eq("OK"))
    return _count_credits(accounts, 0.0)


def node_sector(bench_nodes: pd.Series) -> pd.Series:
    """Sector name of CIMS.<jurisdiction>.<province>.<sector>... branches."""
    return bench_nodes.astype("string").str.split(".", regex=False).str[3]


def sector_summary(accounts: pd.DataFrame) -> pd.DataFrame:
    """Credit positions by sector, the same sums as the province summary."""
    return summarize_credit_accounts(
        accounts.assign(sector=node_sector(accounts["bench_node"])), ["sector", "year"]
    )


def zero_graph_benchmarks(model, year: int | str) -> int:
    """Remove the output rebate from CIMS costs for one unsolved year.

    Emissions stay fully priced; only `benchmark x tax` stops being subtracted from node
    prices and technology costs. Returns the number of benchmark values set to zero.
    """
    year = str(year)
    zeroed = 0
    for _, data in model.graph.nodes(data=True):
        year_data = data[year]
        holders = [year_data, *year_data.get(PARAM.technologies, {}).values()]
        for holder in holders:
            benchmark = holder.get(PARAM.benchmark)
            if not isinstance(benchmark, dict):
                continue
            for emission_types in benchmark.values():
                for value in emission_types.values():
                    if value.get(PARAM.year_value):
                        value[PARAM.year_value] = 0.0
                        zeroed += 1
    return zeroed


def evaluate_candidate(
    checkpoint_bytes: bytes | ReusableYearModel,
    market_price: float,
    year: int | str,
    benchmarks: pd.DataFrame,
    tax_targets: pd.DataFrame,
    activity_units: dict[str, str],
    *,
    strict: bool = True,
    run_kwargs: dict | None = None,
    candidate_policy_paths: Iterable[str | Path] | None = None,
    zero_lcc_benchmarks: bool = False,
) -> dict:
    """Restore, price, solve, and account for one independent candidate trial.

    `market_price` is one price, or {market_id: price} when `tax_targets` and `benchmarks`
    carry a `market_id` column (CIMS.obps_multimarket). `zero_lcc_benchmarks` removes the
    output rebate from CIMS costs only; accounting still uses `benchmarks`
    (CIMS.obps_allocation_effect).
    """
    total_started = time.perf_counter()
    restore_started = total_started
    if isinstance(checkpoint_bytes, ReusableYearModel):
        model = checkpoint_bytes.fresh()
    else:
        model = load_checkpoint_frozen(checkpoint_bytes)
    restore_seconds = time.perf_counter() - restore_started
    year = str(year)
    expected_year = _next_unsolved_year(model)
    if year != expected_year:
        raise ValueError(f"Candidate year must be {expected_year}, not {year}")

    tax_started = time.perf_counter()
    applied_policy_rows = apply_candidate_policy_files(
        model, year, candidate_policy_paths
    )
    if isinstance(market_price, dict):
        if set(market_price) != set(tax_targets["market_id"]):
            raise ValueError("market_price must give exactly one price per market_id")
        applied_tax = pd.concat(
            [
                apply_candidate_tax(
                    model, price, year, tax_targets[tax_targets["market_id"].eq(market)]
                ).assign(market_id=market)
                for market, price in market_price.items()
            ],
            ignore_index=True,
        )
    else:
        applied_tax = apply_candidate_tax(model, market_price, year, tax_targets)
    zeroed_benchmarks = zero_graph_benchmarks(model, year) if zero_lcc_benchmarks else 0
    tax_apply_seconds = time.perf_counter() - tax_started
    options = {
        "equilibrium_threshold": 0.05,
        "max_iterations": 10,
        "show_warnings": False,
    }
    if run_kwargs:
        forbidden = {"start_year", "stop_after"} & set(run_kwargs)
        if forbidden:
            raise ValueError("run_kwargs cannot override candidate year bounds")
        options.update(run_kwargs)
    model_run_started = time.perf_counter()
    model.run(start_year=year, stop_after=year, **options)
    model_run_seconds = time.perf_counter() - model_run_started
    required_equilibria = int(options.get("num_equilibrium_iterations", 2))
    model_converged = model.equilibrium_count >= required_equilibria

    accounting_started = time.perf_counter()
    accounts = model_year_accounts(model, year, benchmarks, activity_units)
    problems = accounts[
        accounts["market_active"] & accounts["account_status"].ne("OK")
    ].copy()
    if strict and not problems.empty:
        statuses = ", ".join(sorted(problems["account_status"].unique()))
        raise ValueError(f"Candidate OBPS accounts are incomplete: {statuses}")
    accounting_seconds = time.perf_counter() - accounting_started
    convergence = getattr(model, "convergence_by_year", {}).get(year, {})
    equilibrium_tail = getattr(model, "equilibrium_history_by_year", {}).get(year, [])[-5:]

    return {
        "model": model,
        "market_price": (
            dict(market_price) if isinstance(market_price, dict) else float(market_price)
        ),
        "year": int(year),
        "tax_targets": applied_tax,
        "candidate_policy_rows": applied_policy_rows,
        "zeroed_lcc_benchmarks": zeroed_benchmarks,
        "accounts": accounts,
        "market_summary": summarize_credit_accounts(accounts, ["year"]),
        "province_summary": summarize_credit_accounts(accounts, ["prov", "year"]),
        "sector_summary": sector_summary(accounts),
        "market_id_summary": (
            summarize_credit_accounts(accounts, ["market_id", "year"])
            if "market_id" in accounts
            else None
        ),
        "account_problems": problems,
        "model_converged": model_converged,
        "convergence": convergence,
        "equilibrium_tail": equilibrium_tail,
        "timing": {
            "restore_seconds": restore_seconds,
            "tax_apply_seconds": tax_apply_seconds,
            "model_run_seconds": model_run_seconds,
            "accounting_seconds": accounting_seconds,
            "total_seconds": time.perf_counter() - total_started,
            "model_iterations": convergence.get("iterations"),
        },
    }


BANKING_MODES = ("fifo-5yr", "no-expiry", "none")
TERMINAL_BANK_MODES = ("report", "write-off")
BANK_LIFETIME_YEARS = 5  # Vintage t is usable in t and t+5, not t+10.


def usable_bank(bank: dict[int, float], year: int, banking: str) -> dict[int, float]:
    """Banked vintages that may be surrendered in `year`, oldest first."""
    if banking not in BANKING_MODES:
        raise ValueError(f"banking must be one of {BANKING_MODES}")
    if banking == "none":
        return {}
    return {
        vintage: quantity
        for vintage, quantity in sorted(bank.items())
        if quantity > 0 and (banking == "no-expiry" or year - vintage <= BANK_LIFETIME_YEARS)
    }


def settle_bank(
    bank: dict[int, float],
    year: int,
    banking: str,
    credits_needed: float,
    credits_generated: float,
    next_year: int | None,
    terminal_bank: str = "report",
    bank_release: float | None = None,
) -> dict:
    """Surrender banked vintages oldest first, then this year's credits, and roll the bank.

    `next_year` is None for the final model year: leftover vintages are then reported as an
    unused bank ("report") or written off ("write-off") instead of expiring.
    `bank_release` caps what holders sell from the bank this year (a minimum selling price); the
    rest stays in the bank and ages as usual.
    """
    if terminal_bank not in TERMINAL_BANK_MODES:
        raise ValueError(f"terminal_bank must be one of {TERMINAL_BANK_MODES}")
    usable = usable_bank(bank, year, banking)
    demand = float(credits_needed)
    release = math.inf if bank_release is None else float(bank_release)
    surrendered = {}
    for vintage, quantity in usable.items():
        surrendered[vintage] = min(quantity, demand, release)
        demand -= surrendered[vintage]
        release -= surrendered[vintage]
    current_surrendered = min(float(credits_generated), demand)
    demand -= current_surrendered
    leftover = {vintage: quantity - surrendered[vintage] for vintage, quantity in usable.items()}
    # Add, not assign: a starting bank can hold credits of this year's vintage.
    leftover[year] = leftover.get(year, 0.0) + float(credits_generated) - current_surrendered
    if banking == "none":
        kept = {}
    elif next_year is None or banking == "no-expiry":
        kept = dict(leftover)
    else:
        kept = {v: q for v, q in leftover.items() if next_year - v <= BANK_LIFETIME_YEARS}
    kept = {vintage: quantity for vintage, quantity in kept.items() if quantity > 0}
    written_off = sum(kept.values()) if next_year is None and terminal_bank == "write-off" else 0.0
    if written_off:
        kept = {}
    return {
        "bank_available": sum(usable.values()),
        "bank_surrendered": sum(surrendered.values()),
        "current_credits_surrendered": current_surrendered,
        "residual_excess_demand": demand,
        "credits_banked": leftover[year] if banking != "none" else 0.0,
        "credits_expired": sum(leftover.values()) - sum(kept.values()) - written_off,
        "bank_written_off": written_off,
        "bank_after": kept,
    }


def _next_systematic_candidate(
    trials, seed_price, price_floor, price_ceiling, price_tolerance
):
    """Choose the next economic price without using unconverged market results."""

    def tried(price):
        return any(
            math.isclose(float(trial["market_price"]), float(price)) for trial in trials
        )

    if not trials:
        return {"price": seed_price, "stage": "SEED"}

    active = [trial for trial in trials if bool(trial["market_active"])]
    if not active:
        return {"status": "INACTIVE_MARKET"}
    valid = sorted(
        (
            trial
            for trial in active
            if bool(trial["model_converged"]) and float(trial["market_volume"]) > 0
        ),
        key=lambda trial: float(trial["market_price"]),
    )
    failed = [trial for trial in active if not bool(trial["model_converged"])]
    if not valid:
        for price in (price_ceiling, price_floor):
            if not tried(price):
                return {"price": price, "stage": "CONVERGENCE_ANCHOR"}
        return {"status": "MODEL_NOT_CONVERGED"}

    imbalances = [float(trial["signed_imbalance"]) for trial in valid]
    scale = max(1.0, *(abs(value) for value in imbalances))
    slack = scale * 1e-9
    if any(
        following > current + slack
        for current, following in zip(imbalances, imbalances[1:])
    ):
        return {"status": "NON_MONOTONIC", "direction": "non_monotonic"}

    for lower, upper in zip(valid, valid[1:]):
        low_imbalance = float(lower["signed_imbalance"])
        high_imbalance = float(upper["signed_imbalance"])
        if low_imbalance > 0 > high_imbalance:
            low_price = float(lower["market_price"])
            high_price = float(upper["market_price"])
            bracket = (low_price, high_price)
            if high_price - low_price <= price_tolerance:
                return {
                    "status": "PRICE_TOLERANCE_REACHED",
                    "direction": "nonincreasing",
                    "bracket": bracket,
                }
            price = low_price + low_imbalance * (high_price - low_price) / (
                low_imbalance - high_imbalance
            )
            if not low_price + price_tolerance < price < high_price - price_tolerance:
                price = (low_price + high_price) / 2
            return {
                "price": price,
                "stage": "INTERPOLATION",
                "direction": "nonincreasing",
                "bracket": bracket,
            }

    if all(imbalance > 0 for imbalance in imbalances):
        anchor = valid[-1]
        boundary = price_ceiling
        blockers = sorted(
            (
                trial
                for trial in failed
                if float(trial["market_price"]) > float(anchor["market_price"])
            ),
            key=lambda trial: float(trial["market_price"]),
        )
        binding_status = "CEILING_BINDING"
    elif all(imbalance < 0 for imbalance in imbalances):
        anchor = valid[0]
        boundary = price_floor
        blockers = sorted(
            (
                trial
                for trial in failed
                if float(trial["market_price"]) < float(anchor["market_price"])
            ),
            key=lambda trial: float(trial["market_price"]),
            reverse=True,
        )
        binding_status = "FLOOR_BINDING"
    else:
        return {"status": "NO_BRACKET", "direction": "nonincreasing"}

    if blockers:
        blocker_price = float(blockers[0]["market_price"])
        anchor_price = float(anchor["market_price"])
        bracket = tuple(sorted((anchor_price, blocker_price)))
        if abs(anchor_price - blocker_price) <= price_tolerance:
            return {
                "status": "CONVERGENCE_BOUNDARY",
                "direction": "nonincreasing",
                "bracket": bracket,
            }
        return {
            "price": (anchor_price + blocker_price) / 2,
            "stage": "CONVERGENCE_BOUNDARY",
            "direction": "nonincreasing",
            "bracket": bracket,
        }
    if len(valid) >= 2:
        peer = valid[1] if binding_status == "FLOOR_BINDING" else valid[-2]
        anchor_price = float(anchor["market_price"])
        anchor_imbalance = float(anchor["signed_imbalance"])
        peer_price = float(peer["market_price"])
        peer_imbalance = float(peer["signed_imbalance"])
        slope = (peer_imbalance - anchor_imbalance) / (peer_price - anchor_price)
        if slope < 0:
            projected = anchor_price - anchor_imbalance / slope
            beyond_boundary = (
                projected <= boundary if binding_status == "FLOOR_BINDING" else projected >= boundary
            )
            if beyond_boundary and not tried(boundary):
                return {"price": boundary, "stage": "MARKET_BOUNDARY"}
            trusted = anchor_price + 0.75 * (boundary - anchor_price)
            candidate = (
                max(projected, trusted)
                if binding_status == "FLOOR_BINDING"
                else min(projected, trusted)
            )
            lower, upper = sorted((anchor_price, boundary))
            if lower + price_tolerance < candidate < upper - price_tolerance and not tried(
                candidate
            ):
                return {
                    "price": candidate,
                    "stage": "SECANT_TRUST_STEP",
                    "direction": "nonincreasing",
                    "bracket": (lower, upper),
                }
    if not tried(boundary):
        anchor_price = float(anchor["market_price"])
        if abs(anchor_price - boundary) <= price_tolerance:
            return {"price": boundary, "stage": "MARKET_BOUNDARY"}
        return {
            "price": (anchor_price + boundary) / 2,
            "stage": "DIRECTIONAL_STEP",
            "direction": "nonincreasing",
            "bracket": tuple(sorted((anchor_price, boundary))),
        }
    return {"status": binding_status, "direction": "nonincreasing"}


def clear_market(
    checkpoint_bytes: bytes | ReusableYearModel,
    year: int | str,
    benchmarks: pd.DataFrame,
    tax_targets: pd.DataFrame,
    activity_units: dict[str, str],
    *,
    price_ceiling: float,
    price_floor: float = 0.0,
    imbalance_tolerance: float,
    probe_count: int = 5,
    max_iterations: int = 30,
    price_tolerance: float = 0.01,
    run_kwargs: dict | None = None,
    allow_backstop: bool = False,
    ceiling_first: bool = False,
    trial_callback=None,
    initial_trials: pd.DataFrame | None = None,
    max_new_trials: int | None = None,
    candidate_policy_paths: Iterable[str | Path] | None = None,
    seed_price: float | None = None,
    retry_run_kwargs: Iterable[dict] | None = None,
    bank_available: float = 0.0,
    accept_floor_surplus: bool = False,
) -> dict:
    """Probe and bisect one explicitly defined market without accepting a near miss."""
    price_ceiling = float(price_ceiling)
    price_floor = float(price_floor)
    imbalance_tolerance = float(imbalance_tolerance)
    price_tolerance = float(price_tolerance)
    seed_price = None if seed_price is None else float(seed_price)
    if not math.isfinite(price_ceiling) or price_ceiling <= 0:
        raise ValueError("price_ceiling must be a finite positive number")
    if not math.isfinite(price_floor) or not 0 <= price_floor < price_ceiling:
        raise ValueError("price_floor must be finite and below price_ceiling")
    if not math.isfinite(imbalance_tolerance) or not 0 <= imbalance_tolerance < 1:
        raise ValueError("imbalance_tolerance must be between zero and one")
    if seed_price is not None and (
        not math.isfinite(seed_price) or not price_floor <= seed_price <= price_ceiling
    ):
        raise ValueError("seed_price must be finite and within the price bounds")
    if not math.isfinite(price_tolerance) or price_tolerance <= 0:
        raise ValueError("price_tolerance must be a finite positive number")
    if probe_count < 2 or max_iterations < 1:
        raise ValueError("probe_count must be at least 2 and max_iterations at least 1")
    if max_new_trials is not None and max_new_trials < 1:
        raise ValueError("max_new_trials must be at least 1")

    year = int(year)
    trials = [] if initial_trials is None else initial_trials.to_dict("records")
    if trials:
        required = {
            "trial",
            "year",
            "market_price",
            "signed_imbalance",
            "imbalance_ratio",
            "market_volume",
            "market_active",
            "model_converged",
            "accepted",
        }
        missing = sorted(required - set(initial_trials.columns))
        if missing:
            raise ValueError(f"initial_trials is missing columns: {', '.join(missing)}")
        if max_new_trials is None:
            raise ValueError("resumed searches require max_new_trials")
        if [int(trial["trial"]) for trial in trials] != list(range(1, len(trials) + 1)):
            raise ValueError("initial_trials must have sequential trial numbers")
        if {int(trial["year"]) for trial in trials} != {year}:
            raise ValueError(f"initial_trials must contain only year {year}")
        if any(bool(trial["accepted"]) for trial in trials):
            raise ValueError("initial_trials cannot include an accepted trial")
        if any(
            not bool(trial["market_active"])
            or not math.isfinite(float(trial["market_price"]))
            or not price_floor <= float(trial["market_price"]) <= price_ceiling
            or not math.isfinite(float(trial["signed_imbalance"]))
            or not math.isfinite(float(trial["imbalance_ratio"]))
            or not math.isfinite(float(trial["market_volume"]))
            or float(trial["market_volume"]) <= 0
            for trial in trials
        ):
            raise ValueError("initial_trials contains an invalid completed trial")
        prices = [float(trial["market_price"]) for trial in trials]
        if len(prices) != len(set(prices)):
            raise ValueError("initial_trials contains duplicate prices")
    diagnostics = {}
    new_trial_count = 0
    base_run_kwargs = dict(run_kwargs or {})
    if {"start_year", "stop_after"} & set(base_run_kwargs):
        raise ValueError("solver profiles cannot override candidate year bounds")
    retry_profiles = []
    for retry in retry_run_kwargs or []:
        profile = {**base_run_kwargs, **dict(retry)}
        forbidden = {"start_year", "stop_after"} & set(profile)
        if forbidden:
            raise ValueError("solver profiles cannot override candidate year bounds")
        if profile != base_run_kwargs and profile not in retry_profiles:
            retry_profiles.append(profile)

    def run_trial(price, stage):
        nonlocal new_trial_count
        candidate_started = time.perf_counter()
        attempts = []
        for attempt_number, profile in enumerate(
            [base_run_kwargs, *retry_profiles], start=1
        ):
            result = evaluate_candidate(
                checkpoint_bytes,
                price,
                year,
                benchmarks,
                tax_targets,
                activity_units,
                strict=True,
                run_kwargs=profile,
                candidate_policy_paths=candidate_policy_paths,
            )
            convergence = result.get("convergence", {})
            tail = result.get("equilibrium_tail", [])
            final = tail[-1] if tail else {}
            attempts.append(
                {
                    "attempt": attempt_number,
                    "run_kwargs": profile,
                    "model_converged": bool(result.get("model_converged", True)),
                    "model_iterations": result.get("timing", {}).get(
                        "model_iterations"
                    ),
                    "equilibrium_count": convergence.get("equilibrium_count"),
                    "final_max_relative_difference": final.get(
                        "max_relative_difference"
                    ),
                    "timing": result.get("timing", {}),
                }
            )
            if result.get("model_converged", True) or attempt_number > len(
                retry_profiles
            ):
                break
            del result
            gc.collect()
        summary = result["market_summary"]
        if len(summary) != 1 or int(summary.iloc[0]["year"]) != year:
            raise ValueError("Candidate must return exactly one market-year summary")
        row = summary.iloc[0]
        if not bool(row["accounts_complete"]):
            raise ValueError("Candidate market accounts are incomplete")
        market_active = bool(row["market_active"])
        bought = float(row["credits_bought"])
        generated = float(
            row.get("surplus_credits_generated", row["credits_sold"])
        )
        if market_active and not all(
            math.isfinite(value) and value >= 0 for value in (bought, generated)
        ):
            raise ValueError("Candidate credit volumes must be finite and non-negative")
        supply = generated + bank_available
        signed = bought - supply if market_active else math.nan
        volume = max(bought, supply) if market_active else math.nan
        ratio = abs(signed) / volume if volume > 0 else 0.0 if market_active else math.nan
        trial = {
            "trial": len(trials) + 1,
            "stage": stage,
            "year": year,
            "market_price": float(price),
            "credits_bought": bought,
            "surplus_credits_generated": generated,
            "credits_sold": generated,
            "signed_imbalance": signed,
            "imbalance_ratio": ratio,
            "market_volume": volume,
            "market_active": market_active,
            "model_converged": bool(result.get("model_converged", True)),
            "bank_available": bank_available,
            "credits_transacted": min(bought, supply),
            "residual_excess_demand": max(signed, 0.0),
            "unused_surplus_credits": max(-signed, 0.0),
            "backstop_active": False,
            "backstop_volume": 0.0,
            "backstop_unit_price": math.nan,
            "backstop_payment": 0.0,
        }
        final_timing = result.get("timing", {})
        timing = {
            key: sum(
                float(attempt["timing"].get(key) or 0) for attempt in attempts
            )
            for key in (
                "restore_seconds",
                "tax_apply_seconds",
                "model_run_seconds",
                "accounting_seconds",
                "total_seconds",
            )
        }
        timing["total_seconds"] = time.perf_counter() - candidate_started
        convergence = result.get("convergence", {})
        equilibrium_tail = result.get("equilibrium_tail", [])
        final_equilibrium = equilibrium_tail[-1] if equilibrium_tail else {}
        largest_change = (final_equilibrium.get("largest_changes") or [{}])[0]
        trial.update(
            {
                "restore_seconds": timing.get("restore_seconds"),
                "tax_apply_seconds": timing.get("tax_apply_seconds"),
                "model_run_seconds": timing.get("model_run_seconds"),
                "accounting_seconds": timing.get("accounting_seconds"),
                "total_seconds": timing.get("total_seconds"),
                "model_iterations": final_timing.get("model_iterations"),
                "solver_attempt_count": len(attempts),
                "solver_attempts_json": json.dumps(attempts, separators=(",", ":")),
                "final_equilibrium_count": convergence.get("equilibrium_count"),
                "final_max_relative_difference": final_equilibrium.get(
                    "max_relative_difference"
                ),
                "final_nodes_above_threshold": final_equilibrium.get(
                    "nodes_above_threshold"
                ),
                "final_largest_change_node": largest_change.get("node"),
                "final_largest_relative_difference": largest_change.get(
                    "relative_difference"
                ),
                "equilibrium_tail_json": json.dumps(
                    equilibrium_tail, separators=(",", ":")
                ),
            }
        )
        trial["accepted"] = (
            market_active
            and trial["model_converged"]
            and volume > 0
            and ratio <= imbalance_tolerance
        )
        trials.append(trial)
        new_trial_count += 1
        diagnostics[trial["trial"]] = {
            "accounts": result["accounts"].copy(),
            "market_summary": result["market_summary"].copy(),
            "province_summary": result["province_summary"].copy(),
        }
        if trial_callback:
            trial_callback(pd.DataFrame(trials))
        return trial, result

    def finish(
        status,
        accepted=None,
        direction=None,
        bracket=None,
        next_candidate=None,
    ):
        if accepted:
            accepted_trial, accepted_result = accepted
            summary = accepted_result["market_summary"].copy()
            for column in (
                "bank_available",
                "credits_transacted",
                "unused_surplus_credits",
                "backstop_active",
                "backstop_volume",
                "backstop_unit_price",
                "backstop_payment",
            ):
                summary[column] = accepted_trial[column]
            accepted_result["market_summary"] = summary
        valid = [
            trial
            for trial in trials
            if trial["market_active"]
            and trial["model_converged"]
            and trial["market_volume"] > 0
        ]
        best = min(valid, key=lambda item: item["imbalance_ratio"]) if valid else None
        diagnostic = diagnostics.get(best["trial"]) if best else None
        output = {
            "status": status,
            "cleared": accepted is not None,
            "year": year,
            "market_price": accepted[0]["market_price"] if accepted else None,
            "model": accepted[1]["model"] if accepted else None,
            "accounts": accepted[1]["accounts"] if accepted else None,
            "market_summary": accepted[1]["market_summary"] if accepted else None,
            "province_summary": accepted[1]["province_summary"] if accepted else None,
            "sector_summary": accepted[1].get("sector_summary") if accepted else None,
            "backstop_active": bool(accepted[0]["backstop_active"]) if accepted else False,
            "backstop_volume": accepted[0]["backstop_volume"] if accepted else 0.0,
            "backstop_unit_price": (
                accepted[0]["backstop_unit_price"]
                if accepted and accepted[0]["backstop_active"]
                else None
            ),
            "backstop_payment": accepted[0]["backstop_payment"] if accepted else 0.0,
            "credits_transacted": (
                accepted[0]["credits_transacted"] if accepted else None
            ),
            "best_price": best["market_price"] if best else None,
            "best_imbalance_ratio": best["imbalance_ratio"] if best else None,
            "diagnostic_price": best["market_price"] if best else None,
            "diagnostic_accounts": diagnostic["accounts"] if diagnostic else None,
            "diagnostic_market_summary": diagnostic["market_summary"] if diagnostic else None,
            "diagnostic_province_summary": (
                diagnostic["province_summary"] if diagnostic else None
            ),
            "monotonic_direction": direction,
            "final_bracket": bracket,
            "next_price": (
                None
                if accepted
                or status in {"CONVERGENCE_BOUNDARY", "PRICE_TOLERANCE_REACHED"}
                else next_candidate
                if next_candidate is not None
                else (float(bracket[0]) + float(bracket[1])) / 2
                if bracket and float(bracket[1]) - float(bracket[0]) > price_tolerance
                else None
            ),
            "trials": pd.DataFrame(trials),
        }
        return output

    if seed_price is not None:
        for _ in range(max_iterations):
            decision = _next_systematic_candidate(
                trials,
                seed_price,
                price_floor,
                price_ceiling,
                price_tolerance,
            )
            if "status" in decision:
                return finish(
                    decision["status"],
                    direction=decision.get("direction"),
                    bracket=decision.get("bracket"),
                )
            if max_new_trials is not None and new_trial_count >= max_new_trials:
                return finish(
                    "PAUSED_BETWEEN_CANDIDATES",
                    direction=decision.get("direction"),
                    bracket=decision.get("bracket"),
                    next_candidate=decision["price"],
                )
            trial, result = run_trial(decision["price"], decision["stage"])
            if trial["accepted"]:
                return finish(
                    "CLEARED",
                    (trial, result),
                    decision.get("direction", "not_required"),
                    decision.get("bracket"),
                )
            if (
                allow_backstop
                and math.isclose(trial["market_price"], price_ceiling)
                and trial["market_active"]
                and trial["model_converged"]
                and trial["market_volume"] > 0
                and trial["signed_imbalance"] > 0
            ):
                trial["accepted"] = True
                trial["backstop_active"] = True
                trial["backstop_volume"] = trial["signed_imbalance"]
                trial["backstop_unit_price"] = price_ceiling
                trial["backstop_payment"] = trial["backstop_volume"] * price_ceiling
                if trial_callback:
                    trial_callback(pd.DataFrame(trials))
                return finish(
                    "CLEARED_WITH_BACKSTOP",
                    (trial, result),
                    "ceiling_binding",
                    decision.get("bracket"),
                )
            if (
                accept_floor_surplus
                and math.isclose(trial["market_price"], price_floor)
                and trial["market_active"]
                and trial["model_converged"]
                and trial["market_volume"] > 0
                and trial["signed_imbalance"] < 0
            ):
                # Surplus left at the floor price is banked or expires; it is not a failure.
                trial["accepted"] = True
                if trial_callback:
                    trial_callback(pd.DataFrame(trials))
                return finish(
                    "CLEARED_AT_FLOOR",
                    (trial, result),
                    "floor_binding",
                    decision.get("bracket"),
                )
            del result
            gc.collect()
        return finish("MAX_ITERATIONS", direction="nonincreasing")

    probe_prices = [
        price_floor
        + (price_ceiling - price_floor) * index / (probe_count - 1)
        for index in range(probe_count)
    ]
    if ceiling_first:
        probe_prices = [probe_prices[-1], *probe_prices[:-1]]
    completed_prices = [float(trial["market_price"]) for trial in trials]
    pending_probes = [
        price
        for price in probe_prices
        if not any(math.isclose(price, completed) for completed in completed_prices)
    ]
    if pending_probes:
        for index, price in enumerate(pending_probes):
            trial, result = run_trial(price, "PROBE")
            if trial["market_active"] and not trial["model_converged"]:
                return finish("MODEL_NOT_CONVERGED")
            if trial["accepted"]:
                return finish("CLEARED_PROBE", (trial, result), "not_required")
            if (
                allow_backstop
                and math.isclose(trial["market_price"], price_ceiling)
                and trial["market_active"]
                and trial["model_converged"]
                and trial["market_volume"] > 0
                and trial["signed_imbalance"] > 0
            ):
                trial["accepted"] = True
                trial["backstop_active"] = True
                trial["backstop_volume"] = trial["signed_imbalance"]
                trial["backstop_unit_price"] = price_ceiling
                trial["backstop_payment"] = trial["backstop_volume"] * price_ceiling
                if trial_callback:
                    trial_callback(pd.DataFrame(trials))
                return finish("CLEARED_WITH_BACKSTOP", (trial, result), "ceiling_binding")
            del result
            gc.collect()
            if max_new_trials is not None and new_trial_count >= max_new_trials:
                remaining = pending_probes[index + 1 :]
                if remaining:
                    return finish(
                        "PAUSED_BETWEEN_CANDIDATES",
                        next_candidate=remaining[0],
                    )
                break

    active = sorted(
        (trial for trial in trials if trial["market_active"]),
        key=lambda trial: trial["market_price"],
    )
    if not active:
        return finish("INACTIVE_MARKET")
    converged = [trial for trial in active if trial["model_converged"]]
    if len(converged) != len(active):
        return finish("MODEL_NOT_CONVERGED")
    positive_volume = [trial for trial in converged if trial["market_volume"] > 0]
    if not positive_volume:
        return finish("NO_MARKET_VOLUME")
    imbalances = [trial["signed_imbalance"] for trial in positive_volume]
    scale = max(1.0, *(abs(value) for value in imbalances))
    slack = scale * 1e-9
    nonincreasing = all(
        following <= current + slack
        for current, following in zip(imbalances, imbalances[1:])
    )
    if not nonincreasing:
        return finish("NON_MONOTONIC", direction="non_monotonic")

    bracket = None
    for lower, upper in zip(positive_volume, positive_volume[1:]):
        if lower["signed_imbalance"] > 0 > upper["signed_imbalance"]:
            bracket = [lower, upper]
            break
    if bracket is None:
        status = (
            "CEILING_BINDING"
            if imbalances[-1] > 0
            else "FLOOR_BINDING"
            if imbalances[0] < 0
            else "NO_BRACKET"
        )
        return finish(status, direction="nonincreasing")

    if max_new_trials is not None and new_trial_count >= max_new_trials:
        return finish(
            "PAUSED_BETWEEN_CANDIDATES",
            direction="nonincreasing",
            bracket=(bracket[0]["market_price"], bracket[1]["market_price"]),
        )

    for _ in range(max_iterations):
        lower, upper = bracket
        low_price = lower["market_price"]
        high_price = upper["market_price"]
        if high_price - low_price <= price_tolerance:
            return finish(
                "PRICE_TOLERANCE_REACHED",
                direction="nonincreasing",
                bracket=(low_price, high_price),
            )
        middle_trial, middle_result = run_trial(
            (low_price + high_price) / 2, "BISECTION"
        )
        middle_imbalance = middle_trial["signed_imbalance"]
        if middle_trial["accepted"]:
            return finish(
                "CLEARED",
                (middle_trial, middle_result),
                "nonincreasing",
                (low_price, high_price),
            )
        if (
            middle_imbalance > lower["signed_imbalance"] + slack
            or middle_imbalance < upper["signed_imbalance"] - slack
        ):
            return finish(
                "NON_MONOTONIC",
                direction="non_monotonic",
                bracket=(low_price, high_price),
            )
        if middle_imbalance > 0:
            bracket[0] = middle_trial
        elif middle_imbalance < 0:
            bracket[1] = middle_trial
        else:
            return finish(
                "NO_MARKET_VOLUME",
                direction="nonincreasing",
                bracket=(low_price, high_price),
            )
        del middle_result
        gc.collect()
        if max_new_trials is not None and new_trial_count >= max_new_trials:
            return finish(
                "PAUSED_BETWEEN_CANDIDATES",
                direction="nonincreasing",
                bracket=(bracket[0]["market_price"], bracket[1]["market_price"]),
            )

    return finish(
        "MAX_ITERATIONS",
        direction="nonincreasing",
        bracket=(bracket[0]["market_price"], bracket[1]["market_price"]),
    )
