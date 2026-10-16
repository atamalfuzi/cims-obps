"""Correct four Schedule 1 benchmark errors in the OBPS source policy files (team decision, 22 Sep 2026).

Run once on data/model_inputs/policies/reference/ref_obps_fed/*.csv, then regenerate the local
overlay with `python -m CIMS.obps_baseline prepare`. Idempotence is NOT guaranteed: the potash swap
and the bitumen scaling would apply again, so run it on unmodified upstream files only.

Against SOR/2019-266 as amended by SOR/2023-240:
  item 24   potash: solution mining 0.232, conventional underground mining 0.0382 (values were swapped)
  item 3.1  surface mining of oil sands 0.0266 t/bbl (file used item 1(b) 0.0544 t/bbl)
  item 7(a) clinker standard applies only to clinker shipped out; the clinker node feeds the plant's
            own cement, so it gets no separate allocation
  item 40   1.58 t/t liquid aluminium belongs to electrolysis (file had item 41's 0.328), and items
            40/41 tighten at 1%/yr, not 2% (section 36). The alumina node is left as is: item 43 is
            facility-specific under section 37.
"""
import glob
import sys

import pandas as pd

SOURCE = "data/model_inputs/policies/reference/ref_obps_fed/*.csv"


def correct_file(path: str) -> int:
    d = pd.read_csv(path, low_memory=False, dtype=str, keep_default_na=False)
    is_benchmark = d["Parameter"].str.strip().str.lower().eq("benchmark")
    value = pd.to_numeric(d["Value"], errors="coerce")
    year = pd.to_numeric(d["Year"], errors="coerce")
    changed = 0

    def rows(suffix):
        return is_benchmark & d["Branch"].str.endswith(suffix)

    conventional, solution = rows("Raw Product.Conventional Mining"), rows("Raw Product.Solution Mining")
    if conventional.any() and solution.any():
        by_year_c = d.loc[conventional].set_index("Year")["Value"]
        by_year_s = d.loc[solution].set_index("Year")["Value"]
        d.loc[conventional, "Value"] = d.loc[conventional, "Year"].map(by_year_s).values
        d.loc[solution, "Value"] = d.loc[solution, "Year"].map(by_year_c).values
        changed += int(conventional.sum() + solution.sum())

    mining = rows("Bitumen.Mining") & value.notna()
    if mining.any():
        d.loc[mining, "Value"] = (value[mining] * (0.0266 / 0.0544)).map(lambda x: f"{x:.12g}")
        changed += int(mining.sum())

    clinker = rows("Portland cement.Clinker") & value.notna()
    if clinker.any():
        d.loc[clinker, "Value"] = "0.0"
        changed += int(clinker.sum())

    electrolysis = rows("Primary Aluminum.Electrolysis") & value.notna()
    if electrolysis.any():
        base = value[electrolysis & year.eq(2020)].iloc[0]
        factor_2pct = value[electrolysis] / base
        factor_1pct = 1 - (1 - factor_2pct) / 2
        d.loc[electrolysis, "Value"] = (1.58 * factor_1pct).map(lambda x: f"{x:.12g}")
        changed += int(electrolysis.sum())

    if changed:
        d.to_csv(path, index=False, lineterminator="\n")
    return changed


if __name__ == "__main__":
    pattern = sys.argv[1] if len(sys.argv) > 1 else SOURCE
    for path in sorted(glob.glob(pattern)):
        print(path, correct_file(path))
