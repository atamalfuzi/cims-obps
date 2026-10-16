"""Build a fixed generation mix (node, year, tech, share) from CER Canada's Energy Future data.

Usage: python tools/build_generation_mix_from_cer.py <electricity-generation-2026.csv> <out.csv> [scenario]

Each CER fuel share is given to the CIMS generation technologies of that fuel that exist at the
node; inside a fuel the split follows the technologies' base-year (2000) shares in the model
inputs, or goes to the first listed technology when the base year has none. Gas goes to combined
cycle at base and shoulder load and to simple cycle at peak load. Peak and shoulder load take
their share from the fuels they can burn first; base load takes the rest, so the province total
by fuel follows CER. Model years 2005-2050; 2000 stays as calibrated.
"""
import glob
import sys

import pandas as pd

FUEL_TECHS = {
    "Coal & Coke": ["Thermal Coal"],
    "Natural Gas": ["Natural Gas CC", "Natural Gas SC"],
    "Hydrogen": ["Natural Gas CC", "Natural Gas SC"],  # no hydrogen turbine in the model; negligible
    "Oil": ["Heavy Fuel Oil", "Diesel", "Natural Gas SC"],
    "Hydro / Wave / Tidal": ["Hydro Reservoir", "Hydro River"],
    "Wind": ["Wind Onshore", "Wind Offshore"],
    "Solar": ["Solar PV"],
    "Uranium": ["Nuclear"],
    "Biomass / Geothermal": ["Biomass", "Waste", "Geoexchange"],
}
PROVINCES = {"Alberta": "AB", "British Columbia": "BC", "Manitoba": "MB", "New Brunswick": "NB",
             "Newfoundland and Labrador": "NL", "Nova Scotia": "NS", "Ontario": "ON",
             "Prince Edward Island": "PE", "Quebec": "QC", "Saskatchewan": "SK"}
YEARS = range(2005, 2055, 5)
BLOCKS = ("Base Load", "Shoulder Load", "Peak Load")


def fuel_of(tech):
    for fuel, techs in FUEL_TECHS.items():
        if fuel != "Hydrogen" and tech in techs:
            return fuel
    return None


def main(cer_path, out_path, scenario="Current Measures"):
    cer = pd.read_csv(cer_path, encoding="utf-8-sig")
    cer = cer[cer["Scenario"].eq(scenario) & cer["Region"].isin(PROVINCES) & cer["Year"].isin(YEARS)]
    cer = cer.assign(Variable=cer["Variable"].replace({"Hydrogen": "Natural Gas"}))
    rows = []
    for path in sorted(glob.glob("data/model_inputs/model/electricity/electricity_*.csv")):
        prov = path.split("electricity_")[-1][:2].upper()
        region = next((name for name, code in PROVINCES.items() if code == prov), None)
        if region is None:
            continue
        model = pd.read_csv(path, low_memory=False)
        parent = f"CIMS.CAN.{prov}.Electricity.Utility Generation"
        requests = model[model["Branch"].eq(parent) & model["Parameter"].eq("service_request")]
        weights = pd.to_numeric(requests.set_index("Target")["Value"], errors="coerce")
        weights = weights / weights.sum()
        blocks = {}
        for block in BLOCKS:
            node = f"{parent}.{block}"
            at_node = model[model["Branch"].eq(node)]
            techs = set(at_node.loc[at_node["Parameter"].eq("technology"), "Technology"])
            if techs and node in weights:
                base = at_node[at_node["Parameter"].eq("market_share_total") & at_node["Year"].eq(2000)]
                base = pd.to_numeric(base.set_index("Technology")["Value"], errors="coerce").fillna(0.0)
                blocks[block] = (node, techs, base, float(weights[node]))
        for year in YEARS:
            target = cer[cer["Region"].eq(region) & cer["Year"].eq(year)].groupby("Variable")["Value"].sum()
            remaining = (target / target.sum()).to_dict()  # province share still to place, by fuel
            # Blocks with the fewest technologies choose first, so the province total can match CER.
            for block in sorted(blocks, key=lambda name: len(blocks[name][1])):
                node, techs, base, weight = blocks[block]
                available = {fuel for fuel in remaining if any(t in techs for t in FUEL_TECHS[fuel])}
                pool = {fuel: remaining[fuel] for fuel in available if remaining[fuel] > 0}
                placed = {}
                if sum(pool.values()) > 0:
                    scale = min(1.0, weight / sum(pool.values()))
                    placed = {fuel: value * scale for fuel, value in pool.items()}
                shortfall = weight - sum(placed.values())
                if shortfall > 1e-12:  # not enough of the fuels this block can burn: fill with gas
                    placed["Natural Gas"] = placed.get("Natural Gas", 0.0) + shortfall
                for fuel, value in placed.items():
                    remaining[fuel] = remaining.get(fuel, 0.0) - min(value, remaining.get(fuel, 0.0))
                shares = {}
                for fuel, value in placed.items():
                    options = [tech for tech in FUEL_TECHS[fuel] if tech in techs] or sorted(techs)[:1]
                    if fuel == "Natural Gas":
                        wanted = "Natural Gas SC" if block == "Peak Load" else "Natural Gas CC"
                        options = [wanted] if wanted in options else options[:1]
                    split = base.reindex(options).fillna(0.0)
                    split = split / split.sum() if split.sum() > 0 else pd.Series({options[0]: 1.0})
                    for tech, part in split.items():
                        if part > 0:
                            shares[tech] = shares.get(tech, 0.0) + value * part
                total = sum(shares.values())
                rows += [{"node": node, "year": year, "tech": tech, "share": value / total} for tech, value in sorted(shares.items())]
    out = pd.DataFrame(rows)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"# Fixed generation mix from CER Canada's Energy Future 2026, scenario: {scenario}.\n")
        handle.write("# Built by tools/build_generation_mix_from_cer.py; province totals by fuel follow CER.\n")
        out.to_csv(handle, index=False, lineterminator="\n", float_format="%.8f")
    print(len(out), "rows;", out["node"].nunique(), "nodes")


if __name__ == "__main__":
    main(*sys.argv[1:4])
