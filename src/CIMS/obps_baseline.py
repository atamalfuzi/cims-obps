"""Prepare, checkpoint, and run the local rolling OBPS market configuration."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

import CIMS
from CIMS.obps import (
    ELECTRICITY_NODE_SUFFIXES,
    MINING_NODE_SUFFIXES,
    TRANSMISSION_NODE_SUFFIX,
    VALID_UNIT_STATUSES,
    audit_benchmark_semantics,
    conversion_factor,
    load_activity_units,
    load_all_benchmarks,
    transmission_benchmark,
)
from CIMS.obps_market import (
    ELECTRICITY_TECH_BENCHMARKS,
    BANKING_MODES,
    TERMINAL_BANK_MODES,
    ReusableYearModel,
    clear_market,
    load_tax_targets,
    settle_bank,
    usable_bank,
)
from CIMS.readers.helpers import collect_base_files
from CIMS.utils.parameter import list as PARAM


MODEL_PATH = Path("data/model_inputs/model")
POLICY_PATH = Path("data/model_inputs/policies")
REFERENCE_POLICY_PATH = Path("data/model_inputs/policies/reference")
SOURCE_OBPS_PATH = REFERENCE_POLICY_PATH / "ref_obps_fed"
LOCAL_POLICY_PATH = Path("data/model_inputs/policies/obps_local")
LOCAL_OBPS_PATH = LOCAL_POLICY_PATH / "ref_obps_fed"
LOCAL_MODEL_PATH = LOCAL_POLICY_PATH / "model"
LOCAL_SETTINGS_PATH = (
    LOCAL_POLICY_PATH / "obps_market_settings" / "obps_market_settings_CIMS.csv"
)
LIGHT_INDUSTRIAL_GDP_PATH = (
    LOCAL_POLICY_PATH / "sources" / "light_industrial_gdp_trajectory.csv"
)
HVAC_STEAM_CAP_PATH = (
    POLICY_PATH / "MS_ON_HVAC_steam_cap" / "MS_ON_HVAC_steam_cap_ON.csv"
)
HVAC_EXISTING_STEAM_PHASEOUT_PATH = (
    LOCAL_POLICY_PATH / "hvac_existing_steam_phaseout" / "hvac_existing_steam_phaseout_ON.csv"
)
YEARS = [2000, 2005, 2010, 2015, 2020, 2025, 2030, 2035, 2040, 2045, 2050]
REGIONS = [
    "CIMS",
    "RoW",
    "CAN",
    "AB",
    "BC",
    "MB",
    "NB",
    "NL",
    "NS",
    "NT",
    "NU",
    "ON",
    "PE",
    "QC",
    "SK",
    "YT",
]
SECTORS = [
    "Coal Mining",
    "Natural Gas",
    "Petroleum Crude",
    "Petroleum Refining",
    "Electricity",
    "Biodiesel",
    "Ethanol",
    "Hydrogen",
    "Mining",
    "Industrial Minerals",
    "Iron and Steel",
    "Metal Smelting",
    "Chemical Products",
    "Pulp and Paper",
    "Light Industrial",
    "Construction",
    "Residential",
    "Commercial",
    "Transportation Passenger",
    "Transportation Freight",
    "Waste",
    "Agriculture",
    "Forestry",
]
MODEL_UPDATES = [
    "fuels",
    "transmission",
    "coal_mining",
    "natural_gas",
    "petroleum_crude",
    "petroleum_refining",
    "electricity",
    "biodiesel",
    "ethanol",
    "hydrogen",
    "mining",
    "industrial_minerals",
    "iron_and_steel",
    "metal_smelting",
    "chemical_products",
    "pulp_and_paper",
    "light_industrial",
    "construction",
    "residential",
    "commercial",
    "transportation_passenger",
    "transportation_freight",
    "waste",
    "agriculture",
    "DCC",
    "DIC",
    "FIC",
    "market_share_limits",
    "exogenous_prices",
]
REFERENCE_POLICIES = [
    "ref_carbon_tax",
    "ref_coal_phase_out",
    "ref_nuclear_ban",
    "ref_nuclear_decommission",
    "ref_clean_electricity",
    "ref_cer",
    "ref_incandescent_phase_out",
    "ref_ldv_zev_federal",
    "ref_ldv_zev_prov",
    "ref_renewable_fuel_content_fed",
    "ref_renewable_fuel_content_prov",
    "ref_waste_methane_large_sites",
]

CSV_COLUMNS = [
    "Branch",
    "Type",
    "Region",
    "Sector",
    "Service",
    "Technology",
    "Parameter",
    "Context",
    "Sub_Context",
    "Target",
    "Source",
    "Unit",
    "Year",
    "Value",
]


def prepare_local_obps_inputs(
    source_dir: str | Path = SOURCE_OBPS_PATH,
    output_dir: str | Path = LOCAL_OBPS_PATH,
    market_start_year: int = 2020,
    light_industrial_trajectory_path: str | Path | None = LIGHT_INDUSTRIAL_GDP_PATH,
) -> dict[str, int]:
    """Create a local corrected overlay without changing Reference inputs."""
    source_dir = Path(source_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if source_dir == output_dir:
        raise ValueError("Source and local OBPS directories must differ")

    files = sorted(
        path
        for path in source_dir.glob("*.csv")
        if path.name.casefold().startswith("ref_obps_fed_")
    )
    if not files:
        raise ValueError(f"No Ref_OBPS_Fed_*.csv files found in {source_dir}")

    light_industrial_values = {}
    if light_industrial_trajectory_path is not None:
        trajectory = pd.read_csv(light_industrial_trajectory_path)
        required = {"service", "year", "benchmark_intensity"}
        if not required.issubset(trajectory.columns):
            raise ValueError("Light Industrial trajectory is missing required columns")
        trajectory["year"] = pd.to_numeric(trajectory["year"], errors="raise").astype(int)
        trajectory["benchmark_intensity"] = pd.to_numeric(
            trajectory["benchmark_intensity"], errors="raise"
        )
        if trajectory.duplicated(["service", "year"]).any():
            raise ValueError("Light Industrial trajectory has duplicate service/year rows")
        for service, group in trajectory.groupby("service"):
            annual = group.set_index("year")["benchmark_intensity"].reindex(
                range(market_start_year, max(YEARS) + 1)
            )
            annual = annual.interpolate().ffill().bfill()
            light_industrial_values.update(
                {(service, year): value for year, value in annual.items()}
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "files": 0,
        "rows": 0,
        "branches_fixed": 0,
        "natural_gas_sectors_fixed": 0,
        "benchmarks_blanked": 0,
        "light_industrial_gdp_rows": 0,
        "transmission_benchmarks_updated": 0,
        "electricity_node_benchmarks_zeroed": 0,
        "mining_benchmark_rows_excluded": 0,
    }
    for source_path in files:
        output_path = output_dir / source_path.name
        temporary_path = output_path.with_suffix(".csv.tmp")
        with source_path.open(newline="", encoding="utf-8-sig") as source_file:
            reader = csv.DictReader(source_file)
            if reader.fieldnames is None:
                raise ValueError(f"Missing CSV header in {source_path}")
            with temporary_path.open("w", newline="", encoding="utf-8") as output_file:
                writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    report["rows"] += 1
                    if "Natural Gas Production" in row["Branch"]:
                        row["Branch"] = row["Branch"].replace(
                            "Natural Gas Production", "Natural Gas.Production"
                        )
                        report["branches_fixed"] += 1
                    if row.get("Sector", "").strip() == "Natural Gas Production":
                        row["Sector"] = "Natural Gas"
                        report["natural_gas_sectors_fixed"] += 1
                    row["Branch"] = row["Branch"].replace(
                        "Natural Gas.Production.Supply.Transmission",
                        "Natural Gas.Production.Transmission",
                    )
                    is_benchmark = row["Parameter"].strip().casefold() == "benchmark"
                    year = int(float(row["Year"])) if row["Year"].strip() else None
                    if is_benchmark and year is not None and year >= market_start_year:
                        if row["Branch"].endswith(MINING_NODE_SUFFIXES):
                            row["Value"] = ""
                            report["mining_benchmark_rows_excluded"] += 1
                        elif row["Branch"].endswith(TRANSMISSION_NODE_SUFFIX):
                            value = transmission_benchmark(year)
                            if value is None:
                                raise ValueError(
                                    f"No transmission benchmark supplied for {year}"
                                )
                            if "Unit" in row:
                                row["Unit"] = "tCO2e/1000m3"
                            row["Value"] = f"{value:.8f}"
                            report["transmission_benchmarks_updated"] += 1
                        elif row["Branch"].endswith(ELECTRICITY_NODE_SUFFIXES):
                            if "Unit" in row:
                                row["Unit"] = "tCO2e/MWh"
                            row["Value"] = "0"
                            report["electricity_node_benchmarks_zeroed"] += 1
                    if (
                        light_industrial_values
                        and is_benchmark
                        and ".Light Industrial." in row["Branch"]
                    ):
                        service = row["Branch"].rsplit(".", 1)[-1]
                        row["Unit"] = "tCO2e/M$ GDP"
                        report["light_industrial_gdp_rows"] += 1
                        if year is not None and year >= market_start_year:
                            try:
                                row["Value"] = light_industrial_values[(service, year)]
                            except KeyError as error:
                                raise ValueError(
                                    f"No GDP benchmark for Light Industrial service {service!r} "
                                    f"in {year}"
                                ) from error
                    if is_benchmark and year is not None and year < market_start_year:
                        row["Value"] = ""
                        report["benchmarks_blanked"] += 1
                    writer.writerow(row)
        temporary_path.replace(output_path)
        report["files"] += 1
    return report


def prepare_local_market_settings(
    output_path: str | Path = LOCAL_SETTINGS_PATH,
) -> Path:
    """Write an explicit Myopic tax-foresight setting for every model sector."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for sector in SECTORS:
            writer.writerow(
                {
                    "Branch": "CIMS",
                    "Type": "Root",
                    "Region": "CIMS",
                    "Parameter": "tax_foresight",
                    "Context": sector,
                    "Value": "Myopic",
                }
            )
    temporary_path.replace(output_path)
    return output_path


def prepare_local_forestry_inputs(
    source_dir: str | Path = MODEL_PATH / "forestry",
    output_dir: str | Path = LOCAL_MODEL_PATH / "forestry",
) -> dict[str, int]:
    """Copy valid Forestry inputs locally and exclude the malformed Nunavut file."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    files = sorted(source_dir.glob("forestry_*.csv"))
    if not files:
        raise ValueError(f"No Forestry model files found in {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"files": 0, "nunavut_file_excluded": 0}
    for source_path in files:
        output_path = output_dir / source_path.name
        if source_path.stem.casefold() == "forestry_nu":
            output_path.unlink(missing_ok=True)
            report["nunavut_file_excluded"] = 1
            continue
        content = source_path.read_text(encoding="utf-8-sig")
        temporary_path = output_path.with_suffix(".csv.tmp")
        temporary_path.write_text(content, encoding="utf-8")
        temporary_path.replace(output_path)
        report["files"] += 1
    return report


def prepare_local_residential_inputs(
    source_dir: str | Path = MODEL_PATH / "residential",
    output_dir: str | Path = LOCAL_MODEL_PATH / "residential",
) -> dict[str, int]:
    """Copy Residential inputs locally with Minor Appliances counted once per dwelling.

    The source files request 12-20 Minor Appliance units per building while each unit carries
    a per-household electricity use (5.0-7.6 GJ), which makes residential electricity demand
    about five times the real value. One unit per building keeps the per-household energy.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    files = sorted(source_dir.glob("residential_*.csv"))
    if not files:
        raise ValueError(f"No Residential model files found in {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"files": 0, "minor_appliance_rows_set_to_one": 0}
    for source_path in files:
        frame = pd.read_csv(source_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        rows = (
            frame["Parameter"].str.strip().str.casefold().eq("service_request")
            & frame["Target"].str.endswith(".Residential.Dwellings.Minor Appliances")
        )
        if not rows.any():
            raise ValueError(f"No Minor Appliances request rows in {source_path}")
        frame.loc[rows, "Value"] = "1.0"
        temporary_path = (output_dir / source_path.name).with_suffix(".csv.tmp")
        frame.to_csv(temporary_path, index=False, lineterminator="\n")
        temporary_path.replace(output_dir / source_path.name)
        report["files"] += 1
        report["minor_appliance_rows_set_to_one"] += int(rows.sum())
    return report


# Metallurgical coal CO2 factor, tCO2/GJ: IPCC 2006 default for coking coal (94.6 kg/GJ). Placeholder until
# the CIMS team sets a Canadian value; the source fuel files have no factor for this fuel.
MET_COAL_CO2_PER_GJ = 0.0946
MET_COAL_BRANCH = "CIMS.Generic Fuels.Metallurgical Coal"


def prepare_local_fuel_inputs(
    source_dir: str | Path = MODEL_PATH / "fuels",
    output_dir: str | Path = LOCAL_MODEL_PATH / "fuels",
) -> dict[str, int]:
    """Copy the fuel inputs locally with a CO2 factor for metallurgical coal.

    Without it, blast furnaces emit nothing from the coal they use: about 9 Mt is missing in
    Ontario steel in 2020 (model 1.7 Mt, real 11 Mt).
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    files = sorted(source_dir.glob("fuels_*.csv"))
    if not files:
        raise ValueError(f"No fuel model files found in {source_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"files": 0, "met_coal_rows_added": 0}
    for source_path in files:
        frame = pd.read_csv(source_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        if source_path.stem == "fuels_CIMS":
            rows = frame["Branch"].eq(MET_COAL_BRANCH)
            if not rows.any():
                raise ValueError(f"No metallurgical coal rows in {source_path}")
            if (rows & frame["Parameter"].eq("emissions") & frame["Context"].eq("CO2")).any():
                raise ValueError(f"{source_path} already has a metallurgical coal CO2 factor")
            factor = dict.fromkeys(frame.columns, "") | {
                "Branch": MET_COAL_BRANCH, "Type": "Service", "Region": "CIMS",
                "Service": "Metallurgical Coal", "Parameter": "emissions", "Context": "CO2",
                "Sub_Context": "Combustion", "Unit": "tCO2/GJ", "Value": str(MET_COAL_CO2_PER_GJ),
                "Source": "IPCC 2006 default for coking coal (placeholder)",
            }
            at = rows[rows].index[-1] + 1
            frame = pd.concat([frame.iloc[:at], pd.DataFrame([factor]), frame.iloc[at:]], ignore_index=True)
            report["met_coal_rows_added"] += 1
        temporary_path = (output_dir / source_path.name).with_suffix(".csv.tmp")
        frame.to_csv(temporary_path, index=False, lineterminator="\n")
        temporary_path.replace(output_dir / source_path.name)
        report["files"] += 1
    return report


# Legal headline price in dollars of each year: $95 in 2025, $170 from 2030 (the source policy files).
HEADLINE_NOMINAL = {2025: 95.0}
# The same headline in the source policy files, model dollars ($170 from 2030 falls about 4% a year).
SOURCE_HEADLINE = {2025: 68.341643, 2030: 100.32135, 2035: 82.639007, 2040: 67.758921, 2045: 55.579408, 2050: 45.789062}
# Price level of 2025 against 2020, the CIMS dollar year: Statistics Canada CPI annual averages 164.2 / 137.0.
CPI_2025_OVER_2020 = 164.2 / 137.0


def rebase_tax_path(
    directory: str | Path = LOCAL_OBPS_PATH,
    pattern: str = "ref_obps_fed_*.csv",
    inflation: float = 0.02,
    index_2025: float = CPI_2025_OVER_2020,
) -> int:
    """Rewrite tax rows after 2020 in 2020 dollars (team decision, Oct 2026): price index index_2025 in
    2025, then 2% a year.

    Run on source values. Each model-year value is multiplied by (nominal / source headline) / index, so
    the federal path becomes nominal / index and other paths (Quebec) move by the same factor. Years
    between model years are linear between them, as in the source files. index_2025 = 95 / 68.341643
    keeps the source 2025 value (2% after 2025 only). Returns rows changed.
    """
    def factor(year):
        nominal = HEADLINE_NOMINAL.get(year, 170.0)
        return nominal / SOURCE_HEADLINE[year] / (index_2025 * (1 + inflation) ** (year - 2025))

    changed = 0
    for path in sorted(Path(directory).glob(pattern)):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        tax = frame["Parameter"].str.strip().str.casefold().eq("tax")
        year = pd.to_numeric(frame["Year"], errors="coerce")
        keys = ["Branch", "Region", "Context", "Sub_Context"]
        picked = frame.index[tax & year.isin([2020, *SOURCE_HEADLINE])]
        source = {(*frame.loc[i, keys], int(year[i])): float(frame.loc[i, "Value"]) for i in picked}

        def model_value(key, y):
            return source[(*key, y)] * (factor(y) if y > 2020 else 1.0)

        rows = frame.index[tax & year.gt(2020) & year.le(2050)]
        for index in rows:
            y, key = int(year[index]), tuple(frame.loc[index, keys])
            low = 2020 + 5 * ((y - 2020) // 5)
            share = (y - low) / 5
            value = model_value(key, low) if not share else (1 - share) * model_value(key, low) + share * model_value(key, low + 5)
            frame.loc[index, "Value"] = str(round(float(value), 6))
        frame.to_csv(path, index=False, lineterminator="\r\n")
        changed += len(rows)
    return changed


def prepare_local_carbon_tax(
    source_dir: str | Path = REFERENCE_POLICY_PATH / "ref_carbon_tax",
    output_dir: str | Path = LOCAL_POLICY_PATH / "ref_carbon_tax",
) -> int:
    """Copy the reference carbon tax files locally with the tax path in 2020 dollars (rebase_tax_path)."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(source_dir).glob("ref_carbon_tax_*.csv"))
    if not files:
        raise ValueError(f"No carbon tax files found in {source_dir}")
    for path in files:
        (output_dir / path.name).write_bytes(path.read_bytes())
    return rebase_tax_path(output_dir, "ref_carbon_tax_*.csv")


def audit_local_obps_inputs(
    bench_dir: str | Path = LOCAL_OBPS_PATH,
    model_dir: str | Path = MODEL_PATH,
) -> tuple[dict[str, int], pd.DataFrame]:
    """Return coverage totals and every unresolved unit or semantic problem."""
    benchmarks = load_all_benchmarks(bench_dir)
    nodes = benchmarks[
        ["bench_node", "prov", "bench_unit", "denom_unit_raw"]
    ].drop_duplicates()
    units = load_activity_units(model_dir, nodes["bench_node"])
    nodes["activity_unit"] = nodes["bench_node"].map(units)
    converted = nodes.apply(
        lambda row: conversion_factor(row["activity_unit"], row["denom_unit_raw"]),
        axis=1,
    )
    nodes[["conversion_factor", "unit_status"]] = pd.DataFrame(
        converted.tolist(), index=nodes.index
    )
    unit_problems = nodes[~nodes["unit_status"].isin(VALID_UNIT_STATUSES)].copy()
    unit_problems["problem_type"] = "UNIT"
    unit_problems["problem_status"] = unit_problems["unit_status"]
    unit_problems["problem_detail"] = "Activity and benchmark units are incompatible."
    semantic_problems = audit_benchmark_semantics(
        benchmarks, technology_accounting=True
    )
    problems = pd.concat([unit_problems, semantic_problems], ignore_index=True, sort=False)
    summary = {
        "benchmark_rows": len(benchmarks),
        "benchmark_nodes": nodes["bench_node"].nunique(),
        "exact_units": int((nodes["unit_status"] == "OK_EXACT").sum()),
        "scaled_units": int((nodes["unit_status"] == "OK_NEEDS_SCALING").sum()),
        "unit_problems": len(unit_problems),
        "semantic_blockers": len(semantic_problems),
        "problems": len(problems),
    }
    return summary, problems


def market_benchmarks(bench_dir: str | Path = LOCAL_OBPS_PATH) -> pd.DataFrame:
    """Load the approved version-1 benchmark scope."""
    benchmarks = load_all_benchmarks(bench_dir)
    return benchmarks[
        ~benchmarks["bench_node"].str.endswith(MINING_NODE_SUFFIXES)
    ].reset_index(drop=True)


def apply_electricity_technology_benchmarks(model) -> int:
    """Attach fuel-specific output benchmarks to existing electricity technologies."""
    applied = 0
    for node in model.graph.nodes:
        if not node.endswith(ELECTRICITY_NODE_SUFFIXES):
            continue
        for year in model.years:
            year = str(year)
            if int(year) < 2020:
                continue
            technologies = model.graph.nodes[node][year].get(PARAM.technologies, {})
            for technology in technologies:
                rate = ELECTRICITY_TECH_BENCHMARKS.get(technology, 0.0)
                benchmark = technologies[technology].get(PARAM.benchmark, {})
                if "CO2" in benchmark and "Combustion" in benchmark["CO2"]:
                    model.set_param(
                        rate,
                        PARAM.benchmark,
                        node,
                        year,
                        tech=technology,
                        context="CO2",
                        sub_context="Combustion",
                        save=False,
                    )
                else:
                    model.create_param(
                        rate,
                        PARAM.benchmark,
                        node,
                        year,
                        tech=technology,
                        context="CO2",
                        sub_context="Combustion",
                        param_source="obps_technology",
                    )
                applied += 1
    return applied


def apply_fixed_generation_mix(model, path: str | Path) -> int:
    """Fix total generation shares from a node,year,tech,share CSV (shares sum to 1 per node-year).

    Quick calibration of the electricity mix to an outside projection. The mix then no longer
    responds to prices in the listed years.
    """
    frame = pd.read_csv(path, comment="#")
    missing = sorted({"node", "year", "tech", "share"} - set(frame.columns))
    if missing:
        raise ValueError(f"Generation mix {path} is missing columns: {', '.join(missing)}")
    fixed: dict[str, dict[str, dict[str, float]]] = {}
    for (node, year), group in frame.groupby(["node", "year"]):
        if node not in model.graph:
            raise ValueError(f"Generation mix node is absent from the model: {node}")
        technologies = model.graph.nodes[node][str(int(year))].get(PARAM.technologies, {})
        unknown = sorted(set(group["tech"]) - set(technologies))
        if unknown:
            raise ValueError(f"Generation mix technologies are absent at {node}: {unknown}")
        total = float(group["share"].sum())
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"Generation mix shares sum to {total} at {node} in {year}")
        fixed.setdefault(node, {})[str(int(year))] = dict(zip(group["tech"], group["share"].astype(float)))
    model.fixed_total_market_shares = fixed
    return sum(len(years) for years in fixed.values())


def build_obps_model(calibrated: bool = False, met_coal: bool = False, local_carbon_tax: bool = False):
    """Build the full-horizon, all-region model used by later checkpoint phases.

    `calibrated` swaps in the local Residential inputs (prepare_local_residential_inputs);
    `met_coal` swaps in the local fuel inputs with a metallurgical coal factor (prepare_local_fuel_inputs);
    `local_carbon_tax` swaps in the carbon tax in 2020 dollars (prepare_local_carbon_tax).
    """
    local = {"residential": calibrated, "fuels": met_coal}
    _, problems = audit_local_obps_inputs()
    if not problems.empty:
        raise ValueError(
            f"OBPS input audit has {len(problems)} unresolved benchmark nodes; "
            "the model is not safe to run"
        )
    return CIMS.Model(
        model_path=str(MODEL_PATH),
        base_model="CIMS_base",
        region_list=list(REGIONS),
        update_files={
            str(MODEL_PATH): [name for name in MODEL_UPDATES if not local.get(name)],
            str(LOCAL_MODEL_PATH): ["forestry", *[name for name, used in local.items() if used]],
            str(REFERENCE_POLICY_PATH): [name for name in REFERENCE_POLICIES if not (local_carbon_tax and name == "ref_carbon_tax")],
            str(POLICY_PATH): ["MS_ON_HVAC_steam_cap"],
            str(LOCAL_POLICY_PATH): ["ref_obps_fed", "obps_market_settings", *(["ref_carbon_tax"] if local_carbon_tax else [])],
        },
        year_list=list(YEARS),
        sector_list=list(SECTORS),
        default_values_csv_path="data/model_inputs/defaults/defaults_Parameters.csv",
        list_csv_path="data/model_inputs/defaults/defaults_Lists.csv",
    )


def _input_manifest(model) -> tuple[str, int]:
    base_paths, _ = collect_base_files(str(MODEL_PATH), "CIMS_base")
    paths = {
        Path(path).resolve()
        for path in (
            list(base_paths)
            + list(model.scenario_model_description_file)
            + [
                "data/model_inputs/defaults/defaults_Parameters.csv",
                "data/model_inputs/defaults/defaults_Lists.csv",
            ]
        )
    }
    manifest = hashlib.sha256()
    workspace = Path.cwd().resolve()
    for path in sorted(paths):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        label = (
            path.relative_to(workspace).as_posix()
            if path.is_relative_to(workspace)
            else str(path)
        )
        manifest.update(f"{label}\0{digest}\n".encode())
    return manifest.hexdigest(), len(paths)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compact_checkpoint_model(model):
    """Discard build-only copies after graph validation and model execution."""
    if model.status not in {"Run paused", "Run completed"}:
        raise ValueError("Only a solved model can be compacted for checkpointing")
    if not model.validator.graph_validation_ran or model.validator.graph_validation_errors:
        raise ValueError("Only a graph-validated model can be compacted for checkpointing")
    for attribute in (
        "_model_reader",
        "_scenario_reader",
    ):
        setattr(model, attribute, None)
    for attribute in (
        "node_dfs",
        "tech_dfs",
        "scenario_node_dfs",
        "scenario_tech_dfs",
    ):
        setattr(model, attribute, {})
    model.validator.model_df = pd.DataFrame()
    model.validator.default_param_df = pd.DataFrame()
    model.validator.index2branch_map = {}
    model.validator.branch2node_index_map = {}
    model.validator.warnings = {}
    return model


def compact_checkpoint(
    checkpoint_path: str | Path, output_path: str | Path | None = None
) -> tuple[Path, Path]:
    """Convert a solved checkpoint without rerunning CIMS or replacing the source."""
    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise ValueError(f"Checkpoint does not exist: {checkpoint_path}")
    output_path = (
        checkpoint_path.with_name(f"{checkpoint_path.stem}_compact.pkl")
        if output_path is None
        else Path(output_path).resolve()
    )
    if output_path == checkpoint_path:
        raise ValueError("Compacted checkpoint must not replace its source")
    if output_path.exists():
        raise ValueError(f"Compacted checkpoint already exists: {output_path}")

    load_started = time.perf_counter()
    model = CIMS.load_model(checkpoint_path)
    load_seconds = time.perf_counter() - load_started
    _compact_checkpoint_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(".tmp.pkl")
    write_started = time.perf_counter()
    model.save_model(str(temporary_path), save_changes=False)
    temporary_path.replace(output_path)
    write_seconds = time.perf_counter() - write_started
    metadata = {
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": _file_sha256(checkpoint_path),
        "source_bytes": checkpoint_path.stat().st_size,
        "checkpoint": str(output_path),
        "checkpoint_sha256": _file_sha256(output_path),
        "checkpoint_bytes": output_path.stat().st_size,
        "size_reduction_fraction": 1
        - output_path.stat().st_size / checkpoint_path.stat().st_size,
        "load_seconds": load_seconds,
        "write_seconds": write_seconds,
        "last_solved_year": model.last_solved_year,
        "model_status": model.status,
        "graph_nodes": len(model.graph),
        "pickle_protocol": pickle.HIGHEST_PROTOCOL,
    }
    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path, metadata_path


def _run_configuration_id(**settings) -> str:
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:8]


def create_historical_checkpoint(
    output_dir: str | Path = "results/obps/checkpoints",
    max_model_iterations: int = 10,
    market_share_relaxation: float = 0.5,
    calibrated: bool = False,
    generation_mix_path: str | Path | None = None,
    met_coal: bool = False,
    local_carbon_tax: bool = False,
) -> tuple[Path, Path]:
    """Solve through 2020 and save only a converged model plus input metadata."""
    if max_model_iterations < 1:
        raise ValueError("max_model_iterations must be at least 1")
    model = build_obps_model(calibrated=calibrated, met_coal=met_coal, local_carbon_tax=local_carbon_tax)
    model.validate_files()
    model.construct_graph()
    technology_benchmark_count = apply_electricity_technology_benchmarks(model)
    if generation_mix_path:
        apply_fixed_generation_mix(model, generation_mix_path)
    model.validate_graph()
    manifest, input_file_count = _input_manifest(model)
    run_settings = {
        "equilibrium_threshold": 0.05,
        "max_model_iterations": max_model_iterations,
        "market_share_relaxation": market_share_relaxation,
        "vintage_weighting": "component_consistency_v1",
        "electricity_subsidy_method": "TECHNOLOGY_OUTPUT_BENCHMARK_V1",
        "electricity_technology_benchmarks": technology_benchmark_count,
        "facility_emissions_method": "ATTRIBUTED_FACILITY_PROCESS_COMBUSTION_ZERO_FLOOR_V3",
        "hvac_steam_cap_sha256": _file_sha256(HVAC_STEAM_CAP_PATH),
        "mining_treatment": "EXCLUDED_FROM_V1_MARKET",
    }
    if calibrated:
        # Added only when used so earlier checkpoints keep their configuration IDs.
        run_settings["calibration"] = "RESIDENTIAL_MINOR_APPLIANCES_ONE_PER_DWELLING_V1"
    if generation_mix_path:
        run_settings["generation_mix_sha256"] = _file_sha256(Path(generation_mix_path))
    if met_coal:
        run_settings["met_coal_co2_per_gj"] = MET_COAL_CO2_PER_GJ
    if local_carbon_tax:
        run_settings["carbon_tax_path"] = "2020_DOLLARS_CPI_TO_2025_THEN_2PCT"
    configuration_id = _run_configuration_id(**run_settings)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        model.run(
            equilibrium_threshold=0.05,
            max_iterations=max_model_iterations,
            show_warnings=False,
            stop_after=2020,
            raise_on_nonconvergence=True,
            market_share_relaxation=market_share_relaxation,
        )
    except RuntimeError as error:
        failure_path = output_dir / (
            f"convergence_failure_{manifest[:12]}_{configuration_id}.json"
        )
        failure_path.write_text(
            json.dumps(
                {
                    "error": str(error),
                    "input_file_count": input_file_count,
                    "input_manifest_sha256": manifest,
                    "run_configuration_id": configuration_id,
                    **run_settings,
                    "convergence_by_year": model.convergence_by_year,
                    "equilibrium_history_by_year": model.equilibrium_history_by_year,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(f"{error}; diagnostics: {failure_path}") from error
    if model.status != "Run paused" or model.last_solved_year != "2020":
        raise RuntimeError("Historical model did not pause cleanly after 2020")
    unconverged = [
        year
        for year, result in model.convergence_by_year.items()
        if not result["converged"]
    ]
    if unconverged:
        raise RuntimeError(
            "Historical model did not converge for years: " + ", ".join(unconverged)
        )

    checkpoint_path = output_dir / (
        f"checkpoint_2020_{manifest[:12]}_{configuration_id}.pkl"
    )
    metadata_path = checkpoint_path.with_suffix(".json")
    _compact_checkpoint_model(model).save_model(
        str(checkpoint_path), save_changes=False
    )
    metadata_path.write_text(
        json.dumps(
            {
                "checkpoint_year": 2020,
                "input_file_count": input_file_count,
                "input_manifest_sha256": manifest,
                "last_solved_year": model.last_solved_year,
                "model_status": model.status,
                "run_configuration_id": configuration_id,
                **run_settings,
                "convergence_by_year": model.convergence_by_year,
                "equilibrium_history_by_year": model.equilibrium_history_by_year,
                "regions": REGIONS,
                "sectors": SECTORS,
                "years": YEARS,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return checkpoint_path, metadata_path


def _select_market_seed(
    statuses, year, first_year, initial_market_price, price_floor, price_ceiling
):
    if year == first_year and initial_market_price is not None:
        seed = float(initial_market_price)
        if not price_floor <= seed <= price_ceiling:
            raise ValueError("initial_market_price must be within the year's price bounds")
        return seed
    prior_prices = [
        float(status["market_price"])
        for status in statuses
        if status.get("cleared") and status.get("market_price") is not None
    ]
    seed = prior_prices[-1] if prior_prices else price_ceiling
    return min(max(seed, price_floor), price_ceiling)


def _load_imported_trials(
    trials_path: str | Path,
    *,
    year: int,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    run_settings: dict,
    headline_price_ceiling: float,
    seed_price: float,
) -> tuple[pd.DataFrame, dict]:
    """Reuse completed trials only when their non-search inputs match exactly."""
    trials_path = Path(trials_path).resolve()
    status_path = trials_path.parent / "status.json"
    pause_path = trials_path.parent / "pause_status.json"
    for path in (trials_path, status_path, pause_path):
        if not path.is_file():
            raise ValueError(f"Imported trial history requires {path}")

    trials = pd.read_csv(trials_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    pause = json.loads(pause_path.read_text(encoding="utf-8"))
    source_method = status.get("market_search_method")
    source_settings = {**run_settings, "market_search_method": source_method}
    expected = {
        "year": year,
        "status": "PAUSED_BETWEEN_CANDIDATES",
        "cleared": False,
        "trial_count": len(trials),
        "headline_price_ceiling": headline_price_ceiling,
        "imbalance_tolerance": run_settings["imbalance_tolerance"],
        "max_model_iterations": run_settings["max_model_iterations"],
        "market_share_relaxation": run_settings["market_share_relaxation"],
        "price_relaxation": run_settings["price_relaxation"],
        "price_floor": run_settings["price_floor"],
        "seed_price": seed_price,
        "electricity_subsidy_method": run_settings["electricity_subsidy_method"],
        "facility_emissions_method": run_settings["facility_emissions_method"],
        "mining_treatment": run_settings["mining_treatment"],
        "solver_retry_method": run_settings["solver_retry_method"],
        "input_checkpoint_sha256": checkpoint_sha256,
        "run_configuration_id": _run_configuration_id(**source_settings),
    }
    mismatches = {
        key: (status.get(key), value)
        for key, value in expected.items()
        if status.get(key) != value
    }
    pause_expected = {
        "year": year,
        "status": "PAUSED_BETWEEN_CANDIDATES",
        "checkpoint_created": False,
        "completed_trial_count": len(trials),
        "all_completed_trials_converged": bool(trials["model_converged"].all()),
        "allow_backstop": run_settings["allow_backstop"],
        "ceiling_first": run_settings["ceiling_first"],
        "probe_count": run_settings["probe_count"],
        "headline_price_ceiling": headline_price_ceiling,
        "seed_price": seed_price,
        "run_configuration_id": expected["run_configuration_id"],
        "input_checkpoint_sha256": checkpoint_sha256,
    }
    mismatches.update(
        {
            f"pause.{key}": (pause.get(key), value)
            for key, value in pause_expected.items()
            if pause.get(key) != value
        }
    )
    if Path(pause.get("resume_checkpoint", "")).resolve() != checkpoint_path.resolve():
        mismatches["pause.resume_checkpoint"] = (
            pause.get("resume_checkpoint"),
            str(checkpoint_path.resolve()),
        )
    if mismatches:
        raise ValueError(f"Imported trial history is incompatible: {mismatches}")

    return trials, {
        "imported_trials_path": str(trials_path),
        "imported_trials_sha256": _file_sha256(trials_path),
        "imported_trial_count": len(trials),
        "imported_run_configuration_id": status["run_configuration_id"],
        "imported_market_search_method": source_method,
    }


def run_rolling_market(
    checkpoint_path: str | Path,
    output_dir: str | Path = "results/obps/rolling",
    years: list[int] | None = None,
    imbalance_tolerance: float = 0.01,
    max_model_iterations: int = 10,
    market_share_relaxation: float = 0.5,
    price_relaxation: float = 1.0,
    price_floor: float = 0.0,
    allow_backstop: bool = False,
    ceiling_first: bool = False,
    probe_count: int = 5,
    resume_trials: bool = False,
    max_new_market_trials: int | None = 1,
    initial_market_price: float | None = None,
    import_trials_path: str | Path | None = None,
    solver_retries: bool = True,
    retire_existing_hvac_steam: bool = True,
    banking: str = "fifo-5yr",
    terminal_bank: str = "report",
    initial_bank: dict[int, float] | None = None,
) -> pd.DataFrame:
    """Clear each forecast year and checkpoint only accepted model states."""
    if max_model_iterations < 1:
        raise ValueError("max_model_iterations must be at least 1")
    checkpoint_path = Path(checkpoint_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    years = years or YEARS[YEARS.index(2020) + 1 :]
    if import_trials_path and resume_trials:
        raise ValueError("Use either import_trials_path or resume_trials, not both")
    if import_trials_path and len(years) != 1:
        raise ValueError("Imported trial history can be used for exactly one year")
    _, input_problems = audit_local_obps_inputs()
    if not input_problems.empty:
        counts = input_problems["problem_status"].value_counts().to_dict()
        raise ValueError(
            f"OBPS input audit blocks rolling execution: {counts}. "
            "Resolve the policy-to-CIMS mappings before running another market search."
        )
    benchmarks = market_benchmarks(LOCAL_OBPS_PATH)
    activity_units = load_activity_units(MODEL_PATH, benchmarks["bench_node"])
    statuses = []
    first_year = min(years)
    for prior_year in YEARS:
        prior_status = output_dir / str(prior_year) / "status.json"
        if prior_year >= first_year:
            break
        if prior_status.exists():
            statuses.append(json.loads(prior_status.read_text(encoding="utf-8")))
    run_settings = {
        "equilibrium_threshold": 0.05,
        "imbalance_tolerance": imbalance_tolerance,
        "max_model_iterations": max_model_iterations,
        "market_share_relaxation": market_share_relaxation,
        "price_relaxation": price_relaxation,
        "price_floor": price_floor,
        "vintage_weighting": "component_consistency_v1",
        "electricity_subsidy_method": "TECHNOLOGY_OUTPUT_BENCHMARK_V1",
        "facility_emissions_method": "ATTRIBUTED_FACILITY_PROCESS_COMBUSTION_ZERO_FLOOR_V3",
        "hvac_steam_cap_sha256": _file_sha256(HVAC_STEAM_CAP_PATH),
        "mining_treatment": "EXCLUDED_FROM_V1_MARKET",
        "allow_backstop": allow_backstop,
        "ceiling_first": ceiling_first,
        "probe_count": probe_count,
        "market_search_method": "PRIOR_PRICE_DIRECTIONAL_INTERPOLATION_V3",
        "solver_retry_method": (
            "BASE_THEN_SHARE_DAMPING_030_020_V1" if solver_retries else "NONE"
        ),
        "initial_market_price": initial_market_price,
        "banking": banking,
        "terminal_bank": terminal_bank,
    }
    if retire_existing_hvac_steam:
        # Added only when used so earlier runs keep their configuration IDs.
        run_settings["hvac_existing_steam_phaseout_sha256"] = _file_sha256(
            HVAC_EXISTING_STEAM_PHASEOUT_PATH
        )
    # Credit bank by vintage: continue from the last saved year, else the supplied opening bank.
    prior_banks = [status["bank_after"] for status in statuses if "bank_after" in status]
    bank = {
        int(vintage): float(quantity)
        for vintage, quantity in (prior_banks[-1] if prior_banks else initial_bank or {}).items()
    }
    run_settings["opening_bank"] = {str(vintage): quantity for vintage, quantity in bank.items()}
    configuration_id = _run_configuration_id(**run_settings)
    # An accepted year's solved model feeds the next year directly instead of re-reading its checkpoint.
    carried_model = None

    for year in years:
        targets = load_tax_targets(
            LOCAL_OBPS_PATH, year, exclude_node_suffixes=(".Mining",)
        )
        ceilings = pd.to_numeric(targets["base_tax"], errors="raise").unique()
        if len(ceilings) != 1:
            raise ValueError(f"Expected one headline price for {year}; got {sorted(ceilings)}")
        seed_price = _select_market_seed(
            statuses,
            year,
            first_year,
            initial_market_price,
            price_floor,
            float(ceilings[0]),
        )
        year_dir = output_dir / str(year)
        year_dir.mkdir(parents=True, exist_ok=True)
        initial_trials = None
        import_metadata = {}
        trials_path = year_dir / "trials.csv"
        checkpoint_read_started = time.perf_counter()
        if carried_model is None:
            checkpoint_bytes = checkpoint_path.read_bytes()
            input_checkpoint_sha256 = hashlib.sha256(checkpoint_bytes).hexdigest()
        else:
            checkpoint_bytes = None
            input_checkpoint_sha256 = statuses[-1]["checkpoint_sha256"]
        if import_trials_path:
            if trials_path.exists():
                raise ValueError(
                    f"Imported trial history requires a fresh output year: {year_dir}"
                )
            initial_trials, import_metadata = _load_imported_trials(
                import_trials_path,
                year=year,
                checkpoint_path=checkpoint_path,
                checkpoint_sha256=input_checkpoint_sha256,
                run_settings=run_settings,
                headline_price_ceiling=float(ceilings[0]),
                seed_price=seed_price,
            )
        if resume_trials and trials_path.exists():
            initial_trials = pd.read_csv(trials_path)
            pause_path = year_dir / "pause_status.json"
            if not pause_path.exists():
                raise ValueError(f"Resume requires {pause_path}")
            pause = json.loads(pause_path.read_text(encoding="utf-8"))
            expected = {
                "year": year,
                "status": "PAUSED_BETWEEN_CANDIDATES",
                "checkpoint_created": False,
                "completed_trial_count": len(initial_trials),
                "all_completed_trials_converged": bool(
                    initial_trials["model_converged"].all()
                ),
                "imbalance_tolerance": imbalance_tolerance,
                "equilibrium_threshold": 0.05,
                "market_share_relaxation": market_share_relaxation,
                "price_relaxation": price_relaxation,
                "price_floor": price_floor,
                "max_model_iterations": max_model_iterations,
                "allow_backstop": allow_backstop,
                "ceiling_first": ceiling_first,
                "probe_count": probe_count,
                "headline_price_ceiling": float(ceilings[0]),
                "seed_price": seed_price,
                "run_configuration_id": configuration_id,
                "input_checkpoint_sha256": input_checkpoint_sha256,
            }
            mismatches = {
                key: (pause.get(key), value)
                for key, value in expected.items()
                if pause.get(key) != value
            }
            if Path(pause.get("resume_checkpoint", "")).resolve() != checkpoint_path.resolve():
                mismatches["resume_checkpoint"] = (
                    pause.get("resume_checkpoint"),
                    str(checkpoint_path),
                )
            if mismatches:
                raise ValueError(f"Resume settings do not match pause_status.json: {mismatches}")
        year_model = ReusableYearModel(
            checkpoint_bytes if carried_model is None else carried_model, year
        )
        del checkpoint_bytes
        carried_model = None
        checkpoint_read_seconds = time.perf_counter() - checkpoint_read_started
        result = clear_market(
            year_model,
            year,
            benchmarks,
            targets,
            activity_units,
            price_ceiling=float(ceilings[0]),
            price_floor=price_floor,
            imbalance_tolerance=imbalance_tolerance,
            probe_count=probe_count,
            allow_backstop=allow_backstop,
            ceiling_first=ceiling_first,
            initial_trials=initial_trials,
            max_new_trials=max_new_market_trials,
            bank_available=sum(usable_bank(bank, year, banking).values()),
            accept_floor_surplus=True,
            candidate_policy_paths=[
                HVAC_STEAM_CAP_PATH,
                *([HVAC_EXISTING_STEAM_PHASEOUT_PATH] if retire_existing_hvac_steam else []),
            ],
            seed_price=seed_price,
            retry_run_kwargs=(
                [
                    {
                        "max_iterations": max(max_model_iterations, 20),
                        "market_share_relaxation": min(market_share_relaxation, 0.3),
                        "price_relaxation": price_relaxation,
                    },
                    {
                        "max_iterations": max(max_model_iterations, 30),
                        "market_share_relaxation": min(market_share_relaxation, 0.2),
                        "price_relaxation": price_relaxation,
                    },
                ]
                if solver_retries
                else []
            ),
            trial_callback=lambda trials: trials.to_csv(
                year_dir / "trials.csv", index=False
            ),
            run_kwargs={
                "equilibrium_threshold": 0.05,
                "max_iterations": max_model_iterations,
                "market_share_relaxation": market_share_relaxation,
                "price_relaxation": price_relaxation,
            },
        )
        result["trials"].to_csv(year_dir / "trials.csv", index=False)
        if result["diagnostic_accounts"] is not None:
            result["diagnostic_accounts"].to_csv(
                year_dir / "best_trial_credits_node_year.csv", index=False
            )
            result["diagnostic_market_summary"].to_csv(
                year_dir / "best_trial_market_summary.csv", index=False
            )
            result["diagnostic_province_summary"].to_csv(
                year_dir / "best_trial_province_summary.csv", index=False
            )
        status = {
            "year": year,
            "status": result["status"],
            "cleared": result["cleared"],
            "market_price": result["market_price"],
            "best_price": result["best_price"],
            "best_imbalance_ratio": result["best_imbalance_ratio"],
            "headline_price_ceiling": float(ceilings[0]),
            "imbalance_tolerance": imbalance_tolerance,
            "trial_count": len(result["trials"]),
            "max_model_iterations": max_model_iterations,
            "market_share_relaxation": market_share_relaxation,
            "price_relaxation": price_relaxation,
            "price_floor": price_floor,
            "seed_price": seed_price,
            "market_search_method": run_settings["market_search_method"],
            "solver_retry_method": run_settings["solver_retry_method"],
            "run_configuration_id": configuration_id,
            "electricity_subsidy_method": run_settings["electricity_subsidy_method"],
            "facility_emissions_method": run_settings["facility_emissions_method"],
            "mining_treatment": run_settings["mining_treatment"],
            "backstop_active": result["backstop_active"],
            "backstop_volume": result["backstop_volume"],
            "backstop_unit_price": result["backstop_unit_price"],
            "backstop_payment": result["backstop_payment"],
            "credits_transacted": result["credits_transacted"],
            "final_bracket": result["final_bracket"],
            "next_price": result["next_price"],
            "checkpoint_read_seconds": checkpoint_read_seconds,
            "input_checkpoint_sha256": input_checkpoint_sha256,
            **import_metadata,
        }
        if result["cleared"]:
            summary = result["market_summary"].iloc[0]
            ledger = settle_bank(
                bank,
                year,
                banking,
                float(summary["credits_bought"]),
                float(summary["surplus_credits_generated"]),
                next_year=year + 5 if year < YEARS[-1] else None,
                terminal_bank=terminal_bank,
            )
            status["bank_before"] = {str(v): q for v, q in bank.items()}
            status.update(ledger)
            status["bank_after"] = {str(v): q for v, q in ledger["bank_after"].items()}
            bank = ledger["bank_after"]
        statuses.append(status)
        (year_dir / "status.json").write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        pd.DataFrame(statuses).to_csv(output_dir / "run_status.csv", index=False)
        if not result["cleared"]:
            if result["status"] == "PAUSED_BETWEEN_CANDIDATES":
                bracket = result["final_bracket"]
                pause = {
                    "year": year,
                    "status": result["status"],
                    "checkpoint_created": False,
                    "completed_trial_count": len(result["trials"]),
                    "all_completed_trials_converged": bool(
                        result["trials"]["model_converged"].all()
                    ),
                    "lower_bracket_price": bracket[0] if bracket else None,
                    "upper_bracket_price": bracket[1] if bracket else None,
                    "next_bisection_price": result["next_price"],
                    "imbalance_tolerance": imbalance_tolerance,
                    "equilibrium_threshold": 0.05,
                    "required_consecutive_equilibria": 2,
                    "market_share_relaxation": market_share_relaxation,
                    "price_relaxation": price_relaxation,
                    "price_floor": price_floor,
                    "max_model_iterations": max_model_iterations,
                    "allow_backstop": allow_backstop,
                    "ceiling_first": ceiling_first,
                    "probe_count": probe_count,
                    "headline_price_ceiling": float(ceilings[0]),
                    "seed_price": seed_price,
                    "run_configuration_id": configuration_id,
                    "input_checkpoint_sha256": input_checkpoint_sha256,
                    "resume_checkpoint": str(checkpoint_path.resolve()),
                    **import_metadata,
                }
                (year_dir / "pause_status.json").write_text(
                    json.dumps(pause, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            else:
                pause_path = year_dir / "pause_status.json"
                if pause_path.exists():
                    pause_path.unlink()
            del result
            gc.collect()
            break

        pause_path = year_dir / "pause_status.json"
        if pause_path.exists():
            pause_path.unlink()
        result["accounts"].to_csv(year_dir / "credits_node_year.csv", index=False)
        result["market_summary"].to_csv(year_dir / "market_summary.csv", index=False)
        result["province_summary"].to_csv(year_dir / "province_summary.csv", index=False)
        if result.get("sector_summary") is not None:
            result["sector_summary"].to_csv(year_dir / "sector_summary.csv", index=False)
        accepted_path = output_dir / f"checkpoint_{year}_{configuration_id}.pkl"
        temporary_path = output_dir / f"checkpoint_{year}_{configuration_id}.tmp.pkl"
        checkpoint_write_started = time.perf_counter()
        _compact_checkpoint_model(result["model"]).save_model(
            str(temporary_path), save_changes=False
        )
        temporary_path.replace(accepted_path)
        status["checkpoint_write_seconds"] = (
            time.perf_counter() - checkpoint_write_started
        )
        checkpoint_hash_started = time.perf_counter()
        checkpoint_hash = _file_sha256(accepted_path)
        status["checkpoint_hash_seconds"] = time.perf_counter() - checkpoint_hash_started
        status["checkpoint"] = str(accepted_path)
        status["checkpoint_sha256"] = checkpoint_hash
        (year_dir / "status.json").write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        checkpoint_path = accepted_path
        carried_model = result["model"]
        del result, year_model
        gc.collect()
        pd.DataFrame(statuses).to_csv(output_dir / "run_status.csv", index=False)

    summary = pd.DataFrame(statuses)
    summary.to_csv(output_dir / "run_status.csv", index=False)
    return summary


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        # String-hash order moves national results by about 2e-5 between processes.
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        sys.exit(subprocess.call([sys.executable, *sys.orig_argv[1:]], env=env))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "audit", "build", "checkpoint", "compact", "roll"]
    )
    parser.add_argument("--checkpoint")
    parser.add_argument("--compact-output")
    parser.add_argument("--max-model-iterations", type=int, default=10)
    parser.add_argument("--market-share-relaxation", type=float, default=0.5)
    parser.add_argument("--price-relaxation", type=float, default=1.0)
    parser.add_argument("--price-floor", type=float, default=0.0)
    parser.add_argument("--initial-market-price", type=float)
    parser.add_argument("--imbalance-tolerance", type=float, default=0.01)
    parser.add_argument("--output-dir", default="results/obps/rolling")
    parser.add_argument("--allow-backstop", action="store_true")
    parser.add_argument(
        "--ceiling-first",
        action="store_true",
        help="retained for legacy direct-probe compatibility",
    )
    parser.add_argument(
        "--probe-count",
        type=int,
        default=5,
        help="retained for legacy direct-probe compatibility",
    )
    parser.add_argument("--resume-trials", action="store_true")
    parser.add_argument("--import-trials")
    parser.add_argument("--max-new-market-trials", type=int, default=1)
    parser.add_argument(
        "--solver-retries", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--retire-existing-hvac-steam",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Retire existing ON Metal Smelting space-heat steam in 2045 and 2050 (data fix agreed with the team)",
    )
    parser.add_argument("--banking", choices=BANKING_MODES, default="fifo-5yr")
    parser.add_argument("--terminal-bank", choices=TERMINAL_BANK_MODES, default="report")
    parser.add_argument(
        "--initial-bank",
        default="",
        help="opening bank as vintage=credits pairs, e.g. 2045=340588.35; used only when the "
        "output folder has no earlier year with a saved bank",
    )
    parser.add_argument(
        "--calibrated",
        action="store_true",
        help="build and checkpoint with the local calibrated Residential inputs",
    )
    parser.add_argument(
        "--met-coal",
        action="store_true",
        help="build and checkpoint with the local fuel inputs (metallurgical coal CO2 factor)",
    )
    parser.add_argument(
        "--local-carbon-tax",
        action="store_true",
        help="build and checkpoint with the local carbon tax in 2020 dollars (prepare_local_carbon_tax)",
    )
    parser.add_argument(
        "--generation-mix", help="node,year,tech,share CSV of fixed total generation shares"
    )
    parser.add_argument("--start-year", type=int, choices=YEARS[5:])
    parser.add_argument("--stop-year", type=int, choices=YEARS[5:])
    arguments = parser.parse_args()

    if arguments.action == "compact":
        if not arguments.checkpoint:
            parser.error("compact requires --checkpoint")
        print(compact_checkpoint(arguments.checkpoint, arguments.compact_output))
        return

    if arguments.action == "prepare":
        print(prepare_local_obps_inputs())
        print(prepare_local_market_settings())
        print(prepare_local_forestry_inputs())
        print(prepare_local_residential_inputs())
        print(prepare_local_fuel_inputs())
        print({"tax_rows_in_2020_dollars": rebase_tax_path()})
        print({"carbon_tax_rows_in_2020_dollars": prepare_local_carbon_tax()})
    summary, problems = audit_local_obps_inputs()
    print(summary)
    if not problems.empty:
        print(problems.to_string(index=False))

    if arguments.action == "build":
        model = build_obps_model(
            calibrated=arguments.calibrated, met_coal=arguments.met_coal, local_carbon_tax=arguments.local_carbon_tax
        )
        model.validate_files()
        model.construct_graph()
        technology_benchmark_count = apply_electricity_technology_benchmarks(model)
        model.validate_graph()
        print(
            f"Validated model graph with {len(model.graph):,} nodes and "
            f"{technology_benchmark_count:,} electricity technology benchmarks"
        )
    elif arguments.action == "checkpoint":
        print(
            create_historical_checkpoint(
                max_model_iterations=arguments.max_model_iterations,
                market_share_relaxation=arguments.market_share_relaxation,
                calibrated=arguments.calibrated,
                generation_mix_path=arguments.generation_mix,
                met_coal=arguments.met_coal,
                local_carbon_tax=arguments.local_carbon_tax,
            )
        )
    elif arguments.action == "roll":
        if not arguments.checkpoint:
            parser.error("roll requires --checkpoint")
        start_year = arguments.start_year or YEARS[5]
        stop_year = arguments.stop_year or YEARS[-1]
        if stop_year < start_year:
            parser.error("--stop-year must not be earlier than --start-year")
        print(
            run_rolling_market(
                arguments.checkpoint,
                output_dir=arguments.output_dir,
                years=[year for year in YEARS if start_year <= year <= stop_year],
                imbalance_tolerance=arguments.imbalance_tolerance,
                max_model_iterations=arguments.max_model_iterations,
                market_share_relaxation=arguments.market_share_relaxation,
                price_relaxation=arguments.price_relaxation,
                price_floor=arguments.price_floor,
                allow_backstop=arguments.allow_backstop,
                ceiling_first=arguments.ceiling_first,
                probe_count=arguments.probe_count,
                resume_trials=arguments.resume_trials,
                max_new_market_trials=arguments.max_new_market_trials,
                initial_market_price=arguments.initial_market_price,
                import_trials_path=arguments.import_trials,
                solver_retries=arguments.solver_retries,
                retire_existing_hvac_steam=arguments.retire_existing_hvac_steam,
                banking=arguments.banking,
                terminal_bank=arguments.terminal_bank,
                initial_bank={
                    int(vintage): float(quantity)
                    for vintage, quantity in (
                        pair.split("=") for pair in arguments.initial_bank.split(",") if pair
                    )
                },
            ).to_string(index=False)
        )


if __name__ == "__main__":
    main()
