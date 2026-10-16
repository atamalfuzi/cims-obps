"""GHGRP 2020 facility emissions by province and model activity group, above a coverage threshold.

Usage:
  python tools/build_ghgrp_coverage_table.py <PDGES-GHGRP-GHGEmissionsGES-2004-Present.csv> <out.csv> [50|provincial]

The input is ECCC's facility file (data-donnees.az.ec.gc.ca, "GHGRP facility greenhouse gas data").
"50" (default) keeps facilities >= 50 kt, as ghgrp_2020_ge50kt_by_prov_sector.csv (reproduced to within
0.07 Mt in one Quebec row). "provincial" uses each system's mandatory threshold (THRESHOLDS_KT). The output
is the second argument of tools/build_obps_calibration_inputs.py.
"""
import sys

import pandas as pd

PROV = {"Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB", "New Brunswick": "NB",
        "Newfoundland and Labrador": "NL", "Nova Scotia": "NS", "Ontario": "ON", "Prince Edward Island": "PE",
        "Quebec": "QC", "Saskatchewan": "SK"}
# Mandatory thresholds, kt CO2e (TIER, BC OBPS, SK Reg 4 s.3/6, federal OBPS, ON EPS, QC SPEDE, NB, NS, NL PSS).
THRESHOLDS_KT = {"AB": 100, "BC": 10, "SK": 25, "MB": 50, "PE": 50, "ON": 50, "QC": 25, "NB": 50, "NS": 50, "NL": 25}
SK_ELECTRICITY_KT = 10
EXACT = {"211141": "Petroleum Crude.Bitumen.In-Situ", "211142": "Petroleum Crude.Bitumen.Mining",
         "211110": "Oil and gas extraction (conventional)", "211113": "Oil and gas extraction (conventional)",
         "486210": "Natural Gas.Transmission", "212396": "Mining.Potash", "325120": "Hydrogen/industrial gas",
         "331110": "Iron and Steel", "324110": "Petroleum Refining", "324190": "Petroleum Refining",
         "324121": "Petroleum Refining", "327990": "other", "327420": "other", "325410": "Chemical Products"}
PREFIX = [("2211", "Electricity"), ("2121", "Coal Mining"), ("2122", "Mining"), ("2123", "Mining"),
          ("3251", "Chemical Products"), ("3252", "Chemical Products"), ("3253", "Chemical Products"),
          ("327", "Industrial Minerals"), ("3313", "Metal Smelting"), ("3314", "Metal Smelting"),
          ("3315", "Metal Smelting"), ("3221", "Pulp and Paper"), ("311", "Light Industrial.Food Tobacco and Beverage"),
          ("312", "Light Industrial.Food Tobacco and Beverage"), ("326", "Light Industrial.Rubber and Plastics"),
          ("336", "Light Industrial.Transportation Equipment")]


def group(naics):
    code = str(naics)
    return EXACT.get(code) or next((g for prefix, g in PREFIX if code.startswith(prefix)), "other")


def main(source, out, mode="50"):
    d = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    c = d.columns  # bilingual headers: reference year, province, NAICS code, total excl. CO2 from biomass
    d = d.rename(columns={c[1]: "year", c[5]: "province", c[10]: "naics", c[76]: "tot"})
    d = d[(d["year"] == 2020) & d["province"].isin(PROV)].copy()
    d["prov"] = d["province"].map(PROV)
    d["tot"] = pd.to_numeric(d["tot"], errors="coerce").fillna(0) / 1e6
    d["sector"] = d["naics"].map(group)
    if mode == "provincial":
        kt = d["prov"].map(THRESHOLDS_KT).where(~(d["prov"].eq("SK") & d["sector"].eq("Electricity")), SK_ELECTRICITY_KT)
    else:
        kt = float(mode)
    table = d[d["tot"] * 1000 >= kt].groupby(["prov", "sector"])["tot"].sum().round(2).reset_index()
    table.to_csv(out, index=False, lineterminator="\n")
    print(f"{len(table)} rows, {table['tot'].sum():.1f} Mt")


if __name__ == "__main__":
    main(*sys.argv[1:4])
