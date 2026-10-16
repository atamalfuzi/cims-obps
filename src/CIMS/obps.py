"""OBPS allocated-permit and credit accounting.

The functions in this module are usable from an outer market-price loop and
the module can also be run as a command-line postprocessor::

    python -m CIMS.obps --results results_general.csv \
        --bench-dir data/model_inputs/policies/reference/ref_obps_fed \
        --outdir results/obps
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


VALID_UNIT_STATUSES = {"OK_EXACT", "OK_NEEDS_SCALING"}
PLACEHOLDER_UNITS = {"unit", "units"}
SEMANTIC_MAPPING_POLICIES = {"block", "exclude"}

TRANSMISSION_NODE_SUFFIX = ".Natural Gas.Production.Transmission"
ELECTRICITY_NODE_SUFFIXES = (
    ".Electricity.Utility Generation.Base Load",
    ".Electricity.Utility Generation.Shoulder Load",
)
MINING_NODE_RULES = (
    (
        ".Mining.Final Product.Metal Open Pit",
        "PRODUCT_SCOPE_MISMATCH",
        "The generic CIMS metal output mixes products whose federal standards "
        "use different products, units, and intensities.",
    ),
    (
        ".Mining.Final Product.Metal Underground",
        "PRODUCT_SCOPE_MISMATCH",
        "The generic CIMS metal output mixes products whose federal standards "
        "use different products, units, and intensities.",
    ),
)
MINING_NODE_SUFFIXES = tuple(rule[0] for rule in MINING_NODE_RULES)

# Compressor-driver conversion at CIMS model years. Annual policy rows use
# linear interpolation between these points.
TRANSMISSION_BENCHMARK_TRAJECTORY = {
    2020: 0.00251083,
    2025: 0.00236018,
    2030: 0.00210910,
    2035: 0.00210910,
    2040: 0.00210910,
    2045: 0.00210910,
    2050: 0.00210910,
}

# These mappings pass a dimensional unit check but do not represent the
# production metric or policy scope attached to the federal standard.
# Common base units: MWh for energy, kg for mass, and m3 for volume.
UNIT_TABLE = {
    "kwh": ("energy", 0.001),
    "mwh": ("energy", 1.0),
    "gwh": ("energy", 1_000.0),
    "twh": ("energy", 1_000_000.0),
    "gj": ("energy", 1.0 / 3.6),
    "tj": ("energy", 1_000.0 / 3.6),
    "pj": ("energy", 1_000_000.0 / 3.6),
    "kg": ("mass", 1.0),
    "tonne": ("mass", 1_000.0),
    "t": ("mass", 1_000.0),
    "kt": ("mass", 1_000_000.0),
    "mt": ("mass", 1_000_000_000.0),
    "m3": ("volume", 1.0),
    "1000m3": ("volume", 1_000.0),
}


def normalize_unit(value) -> str:
    """Return a compact unit spelling suitable for comparisons."""
    if pd.isna(value):
        return ""
    unit = str(value).strip().casefold()
    if unit in {"", "nan", "none"}:
        return ""
    unit = unit.replace(" ", "").replace("m³", "m3").replace("1000m^3", "1000m3")
    unit = unit.replace("tonnes", "tonne")
    if unit.startswith("m3of"):
        return "m3"
    return unit


def benchmark_denominator(benchmark_unit) -> str:
    """Extract the activity denominator from a benchmark unit."""
    if pd.isna(benchmark_unit):
        return ""
    unit = str(benchmark_unit).strip()
    return unit.split("/", 1)[1].strip() if "/" in unit else unit


def conversion_factor(activity_unit, denominator_unit) -> tuple[float | None, str]:
    """Return the factor converting an activity unit to a benchmark unit."""
    activity = normalize_unit(activity_unit)
    denominator = normalize_unit(denominator_unit)

    if not activity:
        return None, "MISSING_ACTIVITY_UNIT"
    if activity in PLACEHOLDER_UNITS:
        return None, "PLACEHOLDER_ACTIVITY_UNIT"
    if not denominator:
        return None, "MISSING_BENCHMARK_UNIT"
    if activity == denominator:
        return 1.0, "OK_EXACT"

    if activity in UNIT_TABLE and denominator in UNIT_TABLE:
        activity_dimension, activity_scale = UNIT_TABLE[activity]
        denominator_dimension, denominator_scale = UNIT_TABLE[denominator]
        if activity_dimension == denominator_dimension:
            return activity_scale / denominator_scale, "OK_NEEDS_SCALING"

    return None, "UNCONVERTIBLE"


def _required_columns(frame: pd.DataFrame, required: Iterable[str], source: Path) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns in {source.name}: {', '.join(missing)}")


def _legacy_benchmark_rows(path: Path) -> pd.DataFrame:
    """Read the legacy benchmark layout whose years are separate columns."""
    raw = pd.read_csv(path, header=None, low_memory=False)
    first_column = raw.iloc[:, 0].astype("string").str.strip()
    header_rows = raw.index[first_column == "Branch"].tolist()
    if not header_rows:
        raise ValueError(f"Could not find a Branch header row in {path.name}")

    header_index = header_rows[0]
    frame = raw.iloc[header_index + 1 :].copy()
    frame.columns = raw.iloc[header_index].tolist()
    frame = frame.dropna(how="all")
    _required_columns(
        frame,
        ["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit"],
        path,
    )

    frame["Parameter"] = frame["Parameter"].astype("string").str.strip().str.casefold()
    frame = frame[frame["Parameter"] == "benchmark"].copy()
    year_columns = []
    for column in frame.columns:
        try:
            year = int(float(column))
        except (TypeError, ValueError):
            continue
        if 1900 <= year <= 2100:
            year_columns.append(column)
    if not year_columns:
        raise ValueError(f"No year columns found in legacy benchmark file {path.name}")

    return frame.melt(
        id_vars=["Branch", "Region", "Context", "Sub_Context", "Unit"],
        value_vars=year_columns,
        var_name="Year",
        value_name="Value",
    )


def load_ref_obps_csv(path: str | Path, market_start_year: int = 2020) -> pd.DataFrame:
    """Load benchmark rows from either current long or legacy wide OBPS CSVs."""
    path = Path(path)
    frame = pd.read_csv(path, low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]

    if {"Year", "Value"}.issubset(frame.columns):
        _required_columns(
            frame,
            ["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            path,
        )
        frame["Parameter"] = frame["Parameter"].astype("string").str.strip().str.casefold()
        frame = frame[frame["Parameter"] == "benchmark"].copy()
    else:
        frame = _legacy_benchmark_rows(path)

    result = frame.rename(
        columns={
            "Branch": "bench_node",
            "Region": "prov",
            "Context": "benchmark_context",
            "Sub_Context": "benchmark_sub_context",
            "Unit": "bench_unit",
            "Year": "year",
            "Value": "benchmark_intensity",
        }
    )[
        [
            "bench_node",
            "prov",
            "year",
            "benchmark_intensity",
            "bench_unit",
            "benchmark_context",
            "benchmark_sub_context",
        ]
    ]

    result["bench_node"] = result["bench_node"].astype("string").str.strip()
    result["prov"] = result["prov"].astype("string").str.strip().str.upper()
    result["year"] = pd.to_numeric(result["year"], errors="coerce")
    result["benchmark_intensity"] = pd.to_numeric(
        result["benchmark_intensity"], errors="coerce"
    )
    result = result.dropna(subset=["bench_node", "prov", "year"])
    result["year"] = result["year"].astype(int)
    result["bench_unit"] = result["bench_unit"].astype("string").str.strip()
    result["denom_unit_raw"] = result["bench_unit"].map(benchmark_denominator)
    result["market_active"] = result["year"] >= market_start_year
    return result


def _deduplicate_benchmarks(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["bench_node", "prov", "year"]
    checked = [
        "benchmark_intensity",
        "bench_unit",
        "benchmark_context",
        "benchmark_sub_context",
    ]
    conflicts = frame.groupby(keys, dropna=False)[checked].nunique(dropna=False).gt(1).any(axis=1)
    if conflicts.any():
        examples = [" | ".join(map(str, key)) for key in conflicts[conflicts].index[:5]]
        raise ValueError("Conflicting duplicate benchmark rows: " + "; ".join(examples))
    return frame.drop_duplicates(keys).sort_values(keys).reset_index(drop=True)


def load_all_benchmarks(
    bench_dir: str | Path,
    provinces: Iterable[str] | None = None,
    market_start_year: int = 2020,
) -> pd.DataFrame:
    """Load and combine every Ref_OBPS_Fed province file in a directory."""
    bench_dir = Path(bench_dir)
    files = sorted(
        path
        for path in bench_dir.glob("*.csv")
        if path.name.casefold().startswith("ref_obps_fed_")
    )
    if not files:
        raise ValueError(f"No Ref_OBPS_Fed_*.csv files found in {bench_dir}")

    benchmark_frames = [load_ref_obps_csv(path, market_start_year) for path in files]
    benchmarks = pd.concat(benchmark_frames, ignore_index=True)
    if provinces:
        selected = {province.strip().upper() for province in provinces}
        benchmarks = benchmarks[benchmarks["prov"].isin(selected)].copy()
    if benchmarks.empty:
        raise ValueError("No benchmark rows remained after loading and filtering")
    return _deduplicate_benchmarks(benchmarks)


def transmission_benchmark(year: int) -> float | None:
    """Return the approved annual transmission benchmark, if in scope."""
    years = np.array(sorted(TRANSMISSION_BENCHMARK_TRAJECTORY), dtype=float)
    if year < years[0] or year > years[-1]:
        return None
    values = np.array(
        [TRANSMISSION_BENCHMARK_TRAJECTORY[int(item)] for item in years], dtype=float
    )
    return float(np.interp(year, years, values))


def audit_benchmark_semantics(
    benchmarks: pd.DataFrame, *, technology_accounting: bool = False
) -> pd.DataFrame:
    """Return known policy-to-CIMS mappings that are unsafe for accounting."""
    available = [
        column
        for column in ("bench_node", "prov", "year", "benchmark_intensity", "bench_unit")
        if column in benchmarks
    ]
    nodes = benchmarks.loc[benchmarks["market_active"], available].drop_duplicates()
    problems = []

    transmission = nodes[nodes["bench_node"].str.endswith(TRANSMISSION_NODE_SUFFIX)].copy()
    if not transmission.empty:
        if {"year", "benchmark_intensity"}.issubset(transmission.columns):
            expected = transmission["year"].map(transmission_benchmark)
            corrected = (
                expected.notna()
                & pd.to_numeric(transmission["benchmark_intensity"], errors="coerce").notna()
                & np.isclose(
                    pd.to_numeric(transmission["benchmark_intensity"], errors="coerce"),
                    expected,
                    rtol=0,
                    atol=5e-9,
                )
                & transmission["bench_unit"].map(benchmark_denominator).map(normalize_unit).eq(
                    "1000m3"
                )
            )
            transmission = transmission[~corrected]
        if not transmission.empty:
            transmission["problem_type"] = "SEMANTIC_MAPPING"
            transmission["problem_status"] = "ACTIVITY_METRIC_MISMATCH"
            transmission["problem_detail"] = (
                "Transmission throughput is safe only with the approved compressor-driver "
                "conversion trajectory in tCO2e/1000m3."
            )
            problems.append(
                transmission.drop_duplicates(["bench_node", "prov", "bench_unit"])
            )

    for suffix in ELECTRICITY_NODE_SUFFIXES:
        matched = nodes[nodes["bench_node"].str.endswith(suffix)].copy()
        if matched.empty:
            continue
        if technology_accounting and "benchmark_intensity" in matched:
            values = pd.to_numeric(matched["benchmark_intensity"], errors="coerce")
            matched = matched[values.isna() | ~np.isclose(values, 0.0, rtol=0, atol=1e-12)]
        if matched.empty:
            continue
        matched["problem_type"] = "SEMANTIC_MAPPING"
        matched["problem_status"] = "TECHNOLOGY_SCOPE_MISMATCH"
        matched["problem_detail"] = (
            "Base/Shoulder nodes are safe only when their node benchmark is zero and "
            "allocated permits are calculated from technology output shares."
        )
        problems.append(matched.drop_duplicates(["bench_node", "prov", "bench_unit"]))

    for suffix, status, detail in MINING_NODE_RULES:
        matched = nodes[nodes["bench_node"].str.endswith(suffix)].copy()
        if "benchmark_intensity" in matched:
            matched = matched[
                pd.to_numeric(matched["benchmark_intensity"], errors="coerce").notna()
            ]
        if matched.empty:
            continue
        matched["problem_type"] = "SEMANTIC_MAPPING"
        matched["problem_status"] = status
        matched["problem_detail"] = detail
        problems.append(matched.drop_duplicates(["bench_node", "prov", "bench_unit"]))
    columns = [
        "bench_node",
        "prov",
        "bench_unit",
        "problem_type",
        "problem_status",
        "problem_detail",
    ]
    if not problems:
        return pd.DataFrame(columns=columns)
    return pd.concat(problems, ignore_index=True)[columns].sort_values(
        ["problem_status", "bench_node"]
    ).reset_index(drop=True)


def apply_semantic_mapping_policy(
    benchmarks: pd.DataFrame, policy: str = "block"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Block unsafe mappings or explicitly exclude them from provisional accounting."""
    if policy not in SEMANTIC_MAPPING_POLICIES:
        raise ValueError(
            f"semantic_mapping_policy must be one of {sorted(SEMANTIC_MAPPING_POLICIES)}"
        )

    exclusions = audit_benchmark_semantics(benchmarks)
    if exclusions.empty:
        return benchmarks.copy(), exclusions
    if policy == "block":
        counts = exclusions["problem_status"].value_counts().to_dict()
        raise ValueError(
            f"Semantic benchmark mappings block accounting: {counts}. "
            "Use policy='exclude' only for explicitly provisional diagnostics."
        )

    excluded_keys = exclusions[["bench_node", "prov"]].drop_duplicates()
    selected = benchmarks.merge(
        excluded_keys.assign(_excluded=True),
        on=["bench_node", "prov"],
        how="left",
    )
    selected = selected[selected["_excluded"].isna()].drop(columns="_excluded")
    exclusions = exclusions.copy()
    exclusions["provisional_treatment"] = "EXCLUDED_FROM_SUPPLY_AND_DEMAND"
    return selected.reset_index(drop=True), exclusions


def add_node_parts(
    frame: pd.DataFrame, column: str = "bench_node", prefix: str = "bench"
) -> pd.DataFrame:
    """Append consistently named columns for each component of a CIMS branch."""
    output = frame.copy()
    parts = (
        output[column]
        .astype("string")
        .fillna("")
        .str.replace(r"[\r\n]+", "", regex=True)
        .str.strip()
        .str.split(".", regex=False, expand=True)
    )
    names = []
    for index in range(parts.shape[1]):
        if index < 3:
            names.append(f"{prefix}_{['model', 'jurisdiction', 'province'][index]}")
        else:
            names.append(f"{prefix}_level_{index - 2}")
    output = output.drop(columns=[name for name in names if name in output], errors="ignore")
    parts.columns = names
    return pd.concat([output.reset_index(drop=True), parts.reset_index(drop=True)], axis=1)


def _usable_unit(value) -> bool:
    normalized = normalize_unit(value)
    return bool(normalized) and normalized not in PLACEHOLDER_UNITS


def load_activity_units(
    model_dir: str | Path, benchmark_nodes: Iterable[str]
) -> dict[str, str]:
    """Read each benchmark node's ``service_provide`` unit from model inputs."""
    benchmark_nodes = set(benchmark_nodes)
    units: dict[str, str] = {}
    normalized_units: dict[str, str] = {}

    for path in sorted(Path(model_dir).rglob("*.csv")):
        try:
            frame = pd.read_csv(
                path,
                usecols=["Branch", "Parameter", "Unit"],
                low_memory=False,
            )
        except ValueError:
            continue
        frame["Branch"] = frame["Branch"].astype("string").str.strip()
        frame["Parameter"] = (
            frame["Parameter"].astype("string").str.strip().str.casefold()
        )
        frame = frame[
            frame["Branch"].isin(benchmark_nodes)
            & frame["Parameter"].eq("service_provide")
            & frame["Unit"].map(_usable_unit)
        ]
        for node, unit in frame[["Branch", "Unit"]].itertuples(index=False):
            node = str(node)
            normalized = normalize_unit(unit)
            if node in normalized_units and normalized_units[node] != normalized:
                raise ValueError(
                    f"Conflicting service_provide units for {node}: "
                    f"{units[node]!r} and {unit!r}"
                )
            units.setdefault(node, str(unit).strip())
            normalized_units.setdefault(node, normalized)
    return units


def extract_node_year_results(
    results_path: str | Path,
    benchmark_nodes: Iterable[str],
    activity_param: str = "quantity_provided",
    unit_fallback_param: str = "service_provide",
    emissions_param: str = "emissions_total_cumul_net",
    key_column: str = "node",
    chunksize: int = 2_000_000,
    activity_units: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream a CIMS results file and aggregate activity/emissions by node-year."""
    benchmark_nodes = set(benchmark_nodes)
    activity_param = activity_param.strip().casefold()
    unit_fallback_param = unit_fallback_param.strip().casefold()
    emissions_param = emissions_param.strip().casefold()
    usecols = [key_column, "year", "parameter", "unit", "value"]

    unit_map: dict[tuple[str, int], object] = {}
    activity_rows = []
    emissions_rows = []

    for chunk in pd.read_csv(
        results_path, usecols=usecols, chunksize=chunksize, low_memory=False
    ):
        chunk["parameter"] = chunk["parameter"].astype("string").str.strip().str.casefold()
        chunk[key_column] = chunk[key_column].astype("string").str.strip()
        chunk["year"] = pd.to_numeric(chunk["year"], errors="coerce")
        chunk = chunk.dropna(subset=["year"])
        chunk["year"] = chunk["year"].astype(int)
        chunk = chunk[chunk[key_column].isin(benchmark_nodes)]
        if chunk.empty:
            continue

        for parameter, overwrite_bad in (
            (activity_param, False),
            (unit_fallback_param, True),
        ):
            unit_rows = chunk[chunk["parameter"] == parameter]
            for row in unit_rows[[key_column, "year", "unit"]].itertuples(index=False):
                key = (str(row[0]), int(row[1]))
                if key not in unit_map or (overwrite_bad and not _usable_unit(unit_map[key])):
                    unit_map[key] = row[2]

        values = chunk.copy()
        values["value"] = pd.to_numeric(values["value"], errors="coerce")
        values = values.dropna(subset=["value"])

        activity = values[values["parameter"] == activity_param]
        if not activity.empty:
            activity_rows.append(
                activity[[key_column, "year", "unit", "value"]].rename(
                    columns={key_column: "bench_node"}
                )
            )

        emissions = values[values["parameter"] == emissions_param]
        if not emissions.empty:
            emissions_rows.append(
                emissions[[key_column, "year", "unit", "value"]].rename(
                    columns={key_column: "bench_node"}
                )
            )

    if not activity_rows:
        raise ValueError(f"No activity rows matched parameter {activity_param!r}")
    if not emissions_rows:
        raise ValueError(f"No emissions rows matched parameter {emissions_param!r}")

    raw_activity = pd.concat(activity_rows, ignore_index=True)
    raw_emissions = pd.concat(emissions_rows, ignore_index=True)

    activity = (
        raw_activity.groupby(["bench_node", "year"], as_index=False)["value"]
        .sum()
        .rename(columns={"value": "activity"})
    )
    mapped_units = pd.DataFrame(
        [(node, year, unit) for (node, year), unit in unit_map.items()],
        columns=["bench_node", "year", "activity_unit_raw"],
    )
    activity = activity.merge(mapped_units, on=["bench_node", "year"], how="left")
    activity["activity_unit_raw"] = activity["activity_unit_raw"].astype("object")

    direct_units = (
        raw_activity.groupby(["bench_node", "year"], as_index=False)["unit"]
        .first()
        .rename(columns={"unit": "direct_activity_unit"})
    )
    activity = activity.merge(direct_units, on=["bench_node", "year"], how="left")
    missing_units = ~activity["activity_unit_raw"].map(_usable_unit)
    activity.loc[missing_units, "activity_unit_raw"] = activity.loc[
        missing_units, "direct_activity_unit"
    ]
    activity = activity.drop(columns="direct_activity_unit")
    if activity_units:
        missing_units = ~activity["activity_unit_raw"].map(_usable_unit)
        activity.loc[missing_units, "activity_unit_raw"] = activity.loc[
            missing_units, "bench_node"
        ].map(activity_units)

    emissions = (
        raw_emissions.groupby(["bench_node", "year"], as_index=False)["value"]
        .sum()
        .rename(columns={"value": "actual_emissions"})
    )
    emission_units = (
        raw_emissions.groupby(["bench_node", "year"], as_index=False)["unit"]
        .first()
        .rename(columns={"unit": "emissions_unit"})
    )
    emissions = emissions.merge(emission_units, on=["bench_node", "year"], how="left")
    return activity, emissions


def calculate_credit_accounts(
    benchmarks: pd.DataFrame,
    activity: pd.DataFrame,
    emissions: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate allocated permits and credit need/generation by node-year."""
    accounts = benchmarks.merge(activity, on=["bench_node", "year"], how="left")
    accounts = accounts.merge(emissions, on=["bench_node", "year"], how="left")

    conversions = accounts.apply(
        lambda row: conversion_factor(row["activity_unit_raw"], row["denom_unit_raw"]),
        axis=1,
    )
    accounts["activity_conversion_factor"] = [result[0] for result in conversions]
    accounts["unit_status"] = [result[1] for result in conversions]
    accounts.loc[~accounts["market_active"], "unit_status"] = "INACTIVE"

    accounts["account_status"] = "OK"
    bad_units = accounts["market_active"] & ~accounts["unit_status"].isin(VALID_UNIT_STATUSES)
    accounts.loc[bad_units, "account_status"] = accounts.loc[bad_units, "unit_status"]
    accounts.loc[
        accounts["market_active"] & accounts["benchmark_intensity"].isna(),
        "account_status",
    ] = "MISSING_BENCHMARK"
    accounts.loc[
        accounts["market_active"] & accounts["actual_emissions"].isna(), "account_status"
    ] = "MISSING_EMISSIONS"
    accounts.loc[
        accounts["market_active"] & accounts["activity"].isna(), "account_status"
    ] = "MISSING_ACTIVITY"
    accounts.loc[~accounts["market_active"], "account_status"] = "INACTIVE"

    allocatable = (
        accounts["market_active"]
        & accounts["activity"].notna()
        & accounts["activity_conversion_factor"].notna()
    )
    accounts["allocated_permits"] = np.where(
        allocatable,
        pd.to_numeric(accounts["benchmark_intensity"], errors="coerce")
        * pd.to_numeric(accounts["activity"], errors="coerce")
        * pd.to_numeric(accounts["activity_conversion_factor"], errors="coerce"),
        np.nan,
    )
    accounts["allocation_method"] = "NODE_BENCHMARK"
    accounts["effective_benchmark_intensity"] = pd.to_numeric(
        accounts["benchmark_intensity"], errors="coerce"
    )
    if "allocated_permits_override" in accounts:
        override = accounts["market_active"] & accounts["allocated_permits_override"].notna()
        accounts.loc[override, "allocated_permits"] = pd.to_numeric(
            accounts.loc[override, "allocated_permits_override"], errors="coerce"
        )
        converted_activity = (
            pd.to_numeric(accounts.loc[override, "activity"], errors="coerce")
            * pd.to_numeric(
                accounts.loc[override, "activity_conversion_factor"], errors="coerce"
            )
        )
        accounts.loc[override, "effective_benchmark_intensity"] = (
            accounts.loc[override, "allocated_permits"] / converted_activity
        )
        if "allocation_method_override" in accounts:
            accounts.loc[override, "allocation_method"] = accounts.loc[
                override, "allocation_method_override"
            ]

    complete = accounts["account_status"] == "OK"
    accounts["net_emissions_minus_allocated_permits"] = np.where(
        complete,
        pd.to_numeric(accounts["actual_emissions"], errors="coerce")
        - accounts["allocated_permits"],
        np.nan,
    )
    accounts["credits_bought"] = accounts[
        "net_emissions_minus_allocated_permits"
    ].clip(lower=0.0)
    accounts["surplus_credits_generated"] = -accounts[
        "net_emissions_minus_allocated_permits"
    ].clip(upper=0.0)
    # Compatibility alias for existing outputs. This is potential generation,
    # not evidence that a credit was transacted.
    accounts["credits_sold"] = accounts["surplus_credits_generated"]
    return add_node_parts(accounts)


def summarize_credit_accounts(
    accounts: pd.DataFrame, group_columns: list[str]
) -> pd.DataFrame:
    """Aggregate credit accounts while preserving inactive and incomplete status."""
    working = accounts.copy()
    working["_active"] = working["market_active"].astype(int)
    working["_valid"] = (working["account_status"] == "OK").astype(int)
    working["_problem"] = (
        working["market_active"] & (working["account_status"] != "OK")
    ).astype(int)

    summary = working.groupby(group_columns, as_index=False).agg(
        market_active=("market_active", "any"),
        benchmark_nodes=("bench_node", "nunique"),
        active_accounts=("_active", "sum"),
        valid_accounts=("_valid", "sum"),
        problem_accounts=("_problem", "sum"),
        credits_bought=("credits_bought", lambda values: values.sum(min_count=1)),
        surplus_credits_generated=(
            "surplus_credits_generated", lambda values: values.sum(min_count=1)
        ),
        credits_sold=("credits_sold", lambda values: values.sum(min_count=1)),
    )
    summary["accounts_complete"] = summary["problem_accounts"] == 0
    summary["net_bought_minus_sold"] = summary["credits_bought"] - summary["credits_sold"]
    denominator = summary[["credits_bought", "credits_sold"]].max(axis=1)
    summary["imbalance_ratio"] = np.where(
        denominator > 0,
        summary["net_bought_minus_sold"].abs() / denominator,
        np.where(denominator == 0, 0.0, np.nan),
    )
    return summary


def run_postprocess(
    results_path: str | Path,
    bench_dir: str | Path,
    output_dir: str | Path | None = None,
    provinces: Iterable[str] | None = None,
    activity_param: str = "quantity_provided",
    unit_fallback_param: str = "service_provide",
    emissions_param: str = "emissions_total_cumul_net",
    key_column: str = "node",
    chunksize: int = 2_000_000,
    market_start_year: int = 2020,
    strict: bool = False,
    model_dir: str | Path | None = None,
    semantic_mapping_policy: str = "block",
) -> dict[str, pd.DataFrame]:
    """Run the OBPS accounting pipeline and optionally write its CSV outputs."""
    benchmarks = load_all_benchmarks(bench_dir, provinces, market_start_year)
    benchmarks, semantic_exclusions = apply_semantic_mapping_policy(
        benchmarks, semantic_mapping_policy
    )
    accounting_scope = (
        "PROVISIONAL_MAPPING_FILTERED_SCOPE"
        if not semantic_exclusions.empty
        else "FULL_AUDITED_SCOPE"
    )
    activity_units = (
        load_activity_units(model_dir, benchmarks["bench_node"].unique())
        if model_dir is not None
        else None
    )
    activity, emissions = extract_node_year_results(
        results_path,
        benchmarks["bench_node"].unique(),
        activity_param,
        unit_fallback_param,
        emissions_param,
        key_column,
        chunksize,
        activity_units,
    )
    solved_years = set(activity["year"]) | set(emissions["year"])
    benchmarks = benchmarks[benchmarks["year"].isin(solved_years)].copy()
    accounts = calculate_credit_accounts(benchmarks, activity, emissions)
    market_summary = summarize_credit_accounts(accounts, ["year"])
    province_summary = summarize_credit_accounts(accounts, ["prov", "year"])
    for frame in (accounts, market_summary, province_summary):
        frame["accounting_scope"] = accounting_scope
        frame["semantic_mapping_policy"] = semantic_mapping_policy
        frame["excluded_semantic_mapping_nodes"] = len(semantic_exclusions)
    problems = accounts[
        accounts["market_active"] & (accounts["account_status"] != "OK")
    ].copy()

    outputs = {
        "benchmarks_long": add_node_parts(benchmarks),
        "activity_node_year": add_node_parts(activity),
        "emissions_node_year": add_node_parts(emissions),
        "credits_node_year": accounts,
        "market_summary": market_summary,
        "province_summary": province_summary,
        "account_problems": problems,
        "semantic_mapping_exclusions": semantic_exclusions,
    }

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in outputs.items():
            if name != "account_problems" or not frame.empty:
                frame.to_csv(output_dir / f"{name}.csv", index=False)

    if strict and not problems.empty:
        statuses = ", ".join(sorted(problems["account_status"].unique()))
        raise ValueError(f"Active OBPS accounts are incomplete: {statuses}")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, help="Path to results_general.csv")
    parser.add_argument("--bench-dir", required=True, help="Directory of Ref_OBPS_Fed CSVs")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--provinces", help="Comma-separated province codes")
    parser.add_argument("--activity-param", default="quantity_provided")
    parser.add_argument("--unit-fallback-param", default="service_provide")
    parser.add_argument("--emissions-param", default="emissions_total_cumul_net")
    parser.add_argument("--key-column", default="node")
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--market-start-year", type=int, default=2020)
    parser.add_argument(
        "--model-dir",
        help="Model-input directory used to recover service_provide activity units",
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument(
        "--semantic-mapping-policy",
        choices=sorted(SEMANTIC_MAPPING_POLICIES),
        default="block",
        help="Block unsafe mappings (default) or exclude them for provisional diagnostics",
    )
    arguments = parser.parse_args()

    provinces = arguments.provinces.split(",") if arguments.provinces else None
    outputs = run_postprocess(
        results_path=arguments.results,
        bench_dir=arguments.bench_dir,
        output_dir=arguments.outdir,
        provinces=provinces,
        activity_param=arguments.activity_param,
        unit_fallback_param=arguments.unit_fallback_param,
        emissions_param=arguments.emissions_param,
        key_column=arguments.key_column,
        chunksize=arguments.chunksize,
        market_start_year=arguments.market_start_year,
        strict=arguments.strict,
        model_dir=arguments.model_dir,
        semantic_mapping_policy=arguments.semantic_mapping_policy,
    )
    accounts = outputs["credits_node_year"]
    print(
        f"Wrote {len(accounts):,} node-year accounts; "
        f"active={int(accounts['market_active'].sum()):,}; "
        f"problems={len(outputs['account_problems']):,}"
    )


if __name__ == "__main__":
    main()
