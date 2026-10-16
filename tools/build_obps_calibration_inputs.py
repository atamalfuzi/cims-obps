"""Build the accounting what-if inputs from the solved 2020 accounts of a calibrated checkpoint.

Usage:
  python tools/build_obps_calibration_inputs.py <credits_node_year_2020.csv> <ghgrp_2020_ge50kt_by_prov_sector.csv>

Writes two files to data/obps_whatif/ (used with --coverage-shares and --benchmark-overrides):

1. coverage_shares_ghgrp2020_calibrated.csv
   share = 2020 emissions of facilities >= 50 kt (ECCC GHGRP) / model 2020 emissions, per province
   and activity group, capped at 1. Below 1 the model covers facilities the OBPS does not (small
   conventional oil, gas processing, cogeneration counted as utility power). Shares above 1 are
   capped because they come from missing intensity in CIMS (steel, chemicals), which scaling both
   emissions and permits would not fix.

2. benchmarks_model_consistent_2020.csv
   All other provinces: every benchmark account gets s x the model's own national
   production-weighted 2020 intensity, where s is the federal stringency (0.90 cement, lime, iron
   and steel, nitrogen fertilizer; 0.80 all others; ECCC OBPS technical backgrounder). The legal
   tightening path after 2020 is kept. This is how the federal standards were set (s x the real national average); here the
   average is the model's, so calibration errors in CIMS intensities do not become credit
   positions.
   Alberta (TIER rule): each account gets its own 2020 intensity x f(year), f = 0.90 in 2020,
   0.88 in 2022, then -2%/yr from 2023 (-4%/yr for oil sands in 2029-2030), held after 2030.
   Where a published high-performance benchmark is less stringent it is used instead (ammonia).
   Newfoundland (NL Management of GHG Regulations s.8): own 2020 intensity x (1 - r), r = 8% in
   2020 rising 2 points a year to 28% in 2030, held after. The model's 2020 intensity stands in for
   the 2016-2018 baseline; process emissions are not separated; offshore absolute targets are
   approximated by the intensity rule.
   Ontario (EPS, Methodology for the TAEL, Aug 2025, Tables 4.1 and 4.2): own 2020 intensity x
   (p x SF_FPE + (1 - p) x SF_nonFPE), p = the account's 2020 process share. SF_FPE = 1.0 in 2022,
   SF_nonFPE = 0.92 (0.80 gas transmission); both fall 2.4 points in 2023 and 1.5 points a year to
   2030 (0.871 / 0.791), held after. The EPS uses facility BEIs or Ontario sector-wide BEIs; in the
   model each Ontario account is the Ontario sector, so both reduce to the own Ontario intensity.
   Years before 2022 use the 2022 factors. Ontario electricity is set in electricity_rates_*.csv.
   Electricity keeps its technology benchmarks unless an electricity rate is given; clinker stays at 0.
"""
import sys

import numpy as np
import pandas as pd

from CIMS.obps_baseline import LOCAL_OBPS_PATH, market_benchmarks

YEARS = [2020, 2025, 2030, 2035, 2040, 2045, 2050]
# Federal OBPS: 90% of the sector average for cement, lime, iron and steel and nitrogen fertilizer
# (high competitiveness risk), 80% for all other activities (ECCC OBPS technical backgrounder).
HIGH_RISK_SECTORS = {"Industrial Minerals", "Iron and Steel"}
HIGH_RISK_NODES = ("Ammonia Methanol",)


def stringency(sector, suffix):
    return 0.90 if sector in HIGH_RISK_SECTORS or suffix.endswith(HIGH_RISK_NODES) else 0.80
# TIER high-performance benchmarks, tCO2e per unit (workshop slides, 2023-2030); held after 2030.
HPB = {"Chemical Products.Chemical Product.Ammonia Methanol": {2025: 1.735, 2030: 1.676}}
# Model activity groups matched to GHGRP NAICS groups (see ghgrp_2020_ge50kt_by_prov_sector.csv).
GROUP_PARTS = {
    "Electricity": ["Electricity"],
    "Petroleum Crude.Bitumen.In-Situ": ["Bitumen.In-Situ"],
    "Petroleum Crude.Bitumen.Mining": ["Bitumen.Mining", "Bitumen.Upgrading"],
    "Oil and gas extraction (conventional)": ["Production.Heavy", "Production.Light Medium", "Supply.Extraction"],
    "Natural Gas.Transmission": ["Production.Transmission"],
    "Coal Mining": ["Coal Mining"], "Mining.Potash": ["Potash"], "Mining": ["Metal Open Pit", "Metal Underground"],
    "Petroleum Refining": ["Petroleum Refining"], "Hydrogen/industrial gas": ["Hydrogen.Production"],
    "Ethanol": ["Ethanol"], "Chemical Products": ["Chemical Products"], "Industrial Minerals": ["Industrial Minerals"],
    "Iron and Steel": ["Iron and Steel"], "Metal Smelting": ["Metal Smelting"], "Pulp and Paper": ["Pulp and Paper"],
    "Light Industrial.Food Tobacco and Beverage": ["Food Tobacco and Beverage"],
    "Light Industrial.Rubber and Plastics": ["Rubber and Plastics"],
    "Light Industrial.Transportation Equipment": ["Transportation Equipment"],
    "Light Industrial.Wood Products": ["Wood Products"],
}


def activity_group(node):
    parts = node.split(".")
    sector, rest = parts[3], ".".join(parts[4:])
    if sector == "Petroleum Crude":
        if "Bitumen.In-Situ" in rest:
            return "Petroleum Crude.Bitumen.In-Situ"
        return "Petroleum Crude.Bitumen.Mining" if "Bitumen" in rest else "Oil and gas extraction (conventional)"
    if sector == "Natural Gas":
        return "Natural Gas.Transmission" if "Transmission" in rest else "Oil and gas extraction (conventional)"
    if sector == "Light Industrial":
        return "Light Industrial." + parts[-1]
    if sector == "Mining":
        return "Mining.Potash" if "Potash" in rest else "Mining"
    return "Hydrogen/industrial gas" if sector == "Hydrogen" else sector


def nl_fraction(year, account):
    """NL Management of GHG Regulations s.8: 8% below own baseline in 2020, +2 points a year to 28% in 2030."""
    return 1.0 - min(0.08 + 0.02 * max(year - 2020, 0), 0.28)


def on_fraction(year, account):
    """Ontario EPS stringency on own intensity, process and other emissions weighted by the 2020 split."""
    decline = 0.0 if year <= 2022 else 0.024 + 0.015 * (min(year, 2030) - 2023)
    other = (0.80 if "Natural Gas.Production.Transmission" in account.bench_node else 0.92) - decline
    process = min(max(account.process_emissions / account.actual_emissions, 0.0), 1.0) if account.actual_emissions > 0 else 0.0
    return process * (1.0 - decline) + (1.0 - process) * other


def bc_fraction(year, account):
    """BC OBPS (B.C. Reg. 249/2015; program guidance March 2026): provincial 2019-2021 product average x RF.

    RF 2024 by sector; the non-process share tightens 1 point a year from 2024, process emissions do
    not. The model's BC account is the BC sector, so the provincial average is its own 2020 intensity.
    Years before 2024 use 2024; held after 2030 (no end year legislated).
    """
    node = account.bench_node
    if "Aluminum" in node:
        rf = 0.95
    elif account.sector == "Metal Smelting":
        rf = 0.85  # lead-zinc and critical-mineral smelting
    elif account.sector == "Mining":
        rf = 0.80  # copper and critical-mineral mining
    elif account.sector in ("Industrial Minerals", "Chemical Products"):
        rf = 0.90
    else:
        rf = 0.65
    process = min(max(account.process_emissions / account.actual_emissions, 0.0), 1.0) if account.actual_emissions > 0 else 0.0
    return rf - (1.0 - process) * 0.01 * (min(max(year, 2024), 2030) - 2024)


def sk_fraction(year, account):
    """SK Standards and Compliance Regulations 2023 Table 1: own baseline x (1 - step x period), period 1 = 2019.

    Step 1.667% for upstream oil and gas, refining/upgrading and gas pipelines, 1.25% otherwise; held
    after 2030 (s.17(4)). Compliance obligations are paused from 1 Apr 2025; not modelled here.
    """
    step = 0.05 / 3 if account.sector in ("Petroleum Crude", "Natural Gas", "Petroleum Refining") else 0.0125
    return 1.0 - step * max(min(year, 2030) - 2018, 0)


def nb_fraction(year, account):
    """NB Reg. 2021-43 Schedule A: own baseline x 99% (2021), then -2 points a year to 82% (2030), held after."""
    if year <= 2020:
        return 1.0
    return 0.99 if year == 2021 else 0.98 - 0.02 * (min(year, 2030) - 2022)


NS_EITE_SECTORS = {"Industrial Minerals", "Pulp and Paper", "Iron and Steel", "Metal Smelting", "Chemical Products"}


def ns_fraction(year, account):
    """NS Reg. 24/2024 Schedule A: own baseline x 99% (EITE) or 98.5% (other) in 2023, -1 or -1.5 points a year to
    92% / 88% in 2030, held after. Which products the Minister approves as EITE is assumed (NS_EITE_SECTORS
    plus rubber and plastics)."""
    if year < 2023:
        return 1.0
    eite = account.sector in NS_EITE_SECTORS or account.bench_node.endswith("Rubber and Plastics")
    first, step = (0.99, 0.01) if eite else (0.985, 0.015)
    return first - step * (min(year, 2030) - 2023)



def tier_fraction(year, account):
    oil_sands = "Bitumen" in account.bench_node
    if year <= 2022:
        return 0.90 - 0.01 * (year - 2020)
    fraction = 0.88 - 0.02 * (min(year, 2030) - 2022)
    if oil_sands and year >= 2029:
        fraction -= 0.02 * (min(year, 2030) - 2028)
    return fraction


def tier_fraction_agreement(year, account):
    """TIER under the Canada-Alberta implementation agreement (May 2026; ClearBlue Markets summary).

    As TIER to 2026 (-2 points a year from 2023), then -1.5 points a year 2027-2030 and -1.0 point
    2031-2040, oil sands -2.0 points throughout (all model oil sands taken as large), held after 2040.
    """
    if year <= 2026:
        return tier_fraction(year, account)
    first, later = (0.02, 0.02) if "Bitumen" in account.bench_node else (0.015, 0.01)
    return 0.80 - first * (min(year, 2030) - 2026) - later * max(min(year, 2040) - 2030, 0)


def main(accounts_path, ghgrp_path, variant=None, tag=None):
    accounts = pd.read_csv(accounts_path)
    tag = f"_{tag}" if tag else ""  # e.g. "metcoal": new file names, so earlier runs keep their inputs
    accounts = accounts[accounts["market_active"]].copy()
    accounts["sector"] = accounts["bench_node"].str.split(".").str[3]
    accounts["suffix"] = accounts["bench_node"].str.split(".").str[3:].str.join(".")
    accounts["group"] = accounts["bench_node"].map(activity_group)
    accounts["members"] = accounts["facility_benchmark_node_list"].fillna(accounts["bench_node"]).str.split(" | ", regex=False)

    # 1. Coverage shares.
    real = pd.read_csv(ghgrp_path).rename(columns={"sector": "group", "tot": "real_Mt"})
    model = accounts.groupby(["prov", "group"])["actual_emissions"].sum().div(1e6).rename("model_Mt").reset_index()
    shares = model.merge(real, on=["prov", "group"], how="left").fillna({"real_Mt": 0.0})
    shares["share"] = np.where(shares["model_Mt"] > 0, (shares["real_Mt"] / shares["model_Mt"]).clip(upper=1.0), 1.0)
    if variant == "provincial":  # BC OBPS excludes energy utilities (they only report)
        shares.loc[shares["prov"].eq("BC") & shares["group"].eq("Electricity"), "share"] = 0.0
    lines = []
    for row in shares[shares["share"] < 1.0].itertuples(index=False):
        for part in GROUP_PARTS[row.group]:
            if accounts["prov"].eq(row.prov).any() and accounts[accounts["prov"].eq(row.prov)]["bench_node"].str.contains("." + part, regex=False).any():
                lines.append(f"{row.prov},{part},{row.share:.4f}")
    if variant in (None, "provincial"):  # the ab-agreement variant only writes its own benchmark file
        name = f"coverage_shares_ghgrp2020_{'provincial' if variant else 'calibrated'}{tag}.csv"
        threshold = ("facilities above each system's own threshold (AB 100, BC 10, SK 25 / 10 electricity,\n"
                     "# QC 25, NL 25, others 50 kt; BC energy utilities excluded, share 0)") if variant else "facilities >= 50 kt"
        with open(f"data/obps_whatif/{name}", "w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"# Coverage share = GHGRP 2020 emissions of {threshold} / model 2020 emissions per province and\n")
            model_note = "residential fix + CER mix" + (" + metallurgical coal factor" if "metcoal" in tag else "")
            handle.write(f"# activity, capped at 1. Model: calibrated checkpoint ({model_note}). Built by\n")
            handle.write("# tools/build_obps_calibration_inputs.py.\nprov,bench_node_part,coverage_share\n")
            handle.write("\n".join(lines) + "\n")

    # 2. Model-consistent benchmarks (federal provinces) and TIER rule (Alberta).
    bench = market_benchmarks(LOCAL_OBPS_PATH)
    bench = bench[bench["year"].isin(YEARS)].set_index(["bench_node", "year"])["benchmark_intensity"]
    usable = accounts[~accounts["sector"].eq("Electricity") & accounts["allocated_permits"].gt(0)]
    national = usable.groupby("suffix")[["actual_emissions", "allocated_permits"]].sum()
    rows = []
    for account in usable.itertuples(index=False):
        base = bench.get((account.bench_node, 2020))
        if not base:
            continue
        ab_rule = tier_fraction_agreement if variant in ("ab-agreement", "provincial") else tier_fraction
        rules = {"AB": ab_rule, "NL": nl_fraction, "ON": on_fraction}
        if variant == "provincial":
            rules.update({"BC": bc_fraction, "SK": sk_fraction, "NB": nb_fraction, "NS": ns_fraction})
        own_rule = rules.get(account.prov)
        if own_rule is None:
            scale = stringency(account.sector, account.suffix) * national.loc[account.suffix, "actual_emissions"] / national.loc[account.suffix, "allocated_permits"]
            for member in account.members:
                rows.append({"prov": account.prov, "bench_node_suffix": ".".join(member.split(".")[3:]), "year": "", "scale": round(scale, 8)})
            continue
        own = account.actual_emissions / account.allocated_permits  # own 2020 intensity / legal 2020 benchmark
        activity = account.allocated_permits / base if len(account.members) == 1 else None
        for year in YEARS:
            legal = bench.get((account.bench_node, year)) or base
            scale = own_rule(year, account) * own * base / legal
            hpb = HPB.get(account.suffix, {}).get(min(year, 2030)) if account.prov == "AB" else None
            if hpb and activity and hpb > scale * legal:
                scale = hpb / legal
            for member in account.members:
                rows.append({"prov": account.prov, "bench_node_suffix": ".".join(member.split(".")[3:]), "year": year, "scale": round(scale, 8)})
    out = pd.DataFrame(rows)
    suffix = {"ab-agreement": "_ab_agreement", "provincial": "_provincial"}.get(variant, "")
    with open(f"data/obps_whatif/benchmarks_model_consistent_2020{suffix}{tag}.csv", "w", encoding="utf-8", newline="\n") as handle:
        if suffix:
            handle.write("# AB here: TIER under the Canada-Alberta implementation agreement (tier_fraction_agreement).\n")
        if variant == "provincial":
            handle.write("# BC, SK, NB, NS: each province's own rule (bc_, sk_, nb_, ns_fraction) on own 2020 intensity.\n")
        handle.write("# Scale factors on the (corrected) legal benchmarks, accounting only. See the docstring of\n")
        handle.write("# tools/build_obps_calibration_inputs.py: federal provinces = s x model national 2020 intensity\n")
        handle.write("# (legal tightening kept); AB = TIER rule, NL = NL regulation s.8, ON = EPS factors, on own 2020 intensity. Electricity, clinker unchanged.\n")
        out.to_csv(handle, index=False, lineterminator="\n")
    print(f"coverage rows {len(lines)}; benchmark rows {len(out)} ({out['prov'].nunique()} provinces)")


if __name__ == "__main__":
    # Optional third argument "ab-agreement": Alberta under the May 2026 agreement, written to
    # benchmarks_model_consistent_2020_ab_agreement.csv (the default file is not touched).
    # "provincial": as ab-agreement plus the BC, SK, NB and NS rules, written to *_provincial.csv; pass the
    # GHGRP table built at each system's threshold (tools/build_ghgrp_coverage_table.py).
    # Optional fourth argument: a tag added to the output file names (e.g. metcoal).
    main(*sys.argv[1:5])
