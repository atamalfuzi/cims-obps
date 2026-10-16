"""Compare a multi-market OBPS run with the real compliance records and check its ledgers.

Usage: python tools/obps_validation_report.py <run_dir> [<run_dir> ...]

Writes <run_dir>/validation_report.md and validation_report.csv. For each market and model year:
obligation (credits bought), own credits generated, offsets used, paid to the fund or backstop,
and price, next to the nearest real year. Also checks the ledger identity and the bank carry
between years, and the checkpoint hashes, so a finished run gets one pass/fail line.
"""
import json
import sys
from pathlib import Path

import pandas as pd

from CIMS.obps_baseline import _file_sha256

# Real records, million tCO2e unless stated. Sources: Alberta TIER compliance workshop 2025 (p.19 table:
# offsets, EPCs and fund credits submitted); Ontario EPS aggregated compliance data (data.ontario.ca,
# Feb 2026); ICAP Saskatchewan OBPS page (Technology Fund C$364.8 M in FY2025, about 4.6 Mt at $80);
# Platts/IETA (TIER credit prices 2025); EPS transfer prices (data.ontario.ca). Alberta 2025: Summary of 2025
# Compliance Results under TIER (open.alberta.ca, Aug 2026; 229 facilities reported Jan-Mar only, so below a full
# year). New Brunswick: NB OBPS Annual Report 2021-2023 (gnb.ca; obligation = fund + performance credits retired).
REAL = {
    "AB_TIER": {
        2020: {"obligation": 20.6, "own_credits": 1.0, "offsets": 1.2, "to_fund": 18.3},
        2021: {"obligation": 19.8, "own_credits": 2.1, "offsets": 5.1, "to_fund": 12.6},
        2022: {"obligation": 20.1, "own_credits": 0.6, "offsets": 2.2, "to_fund": 17.3},
        2023: {"obligation": 20.1, "own_credits": 4.1, "offsets": 7.2, "to_fund": 8.7},
        2024: {"obligation": 18.6, "own_credits": 5.6, "offsets": 7.2, "to_fund": 5.8},
        2025: {"obligation": 15.9, "own_credits": 6.7, "offsets": 6.0, "to_fund": 3.2, "price": "25-30 (2025)"},
    },
    "ON_EPS": {
        2022: {"obligation": 3.10, "own_credits": 0.67, "to_fund": 2.92},
        2023: {"obligation": 4.42, "own_credits": 0.78, "to_fund": 4.01, "price": "48 (transfers)"},
        2024: {"obligation": 4.83, "own_credits": 0.80, "to_fund": 4.00, "price": "60-70 (transfers)"},
    },
    "SK_OBPS": {2024: {"to_fund": 4.6}},
    "NB_OBPS": {
        2021: {"obligation": 0.145, "own_credits": 0.002, "to_fund": 0.143},
        2022: {"obligation": 0.274, "own_credits": 0.022, "to_fund": 0.252},
        2023: {"obligation": 0.348, "own_credits": 0.023, "to_fund": 0.324},
    },
}


# Legal headline price in dollars of that year ($170 held after 2030). The model's prices are in model
# dollars (the tax path in use; since Oct 2026 2020 dollars: CPI to 2025, then 2% a year), so
# price x NOMINAL[year] / headline ceiling = dollars of that year, comparable with real trade prices.
NOMINAL = {2020: 30.0, 2025: 95.0}


def dollars_of_year(price, year, headline_ceiling):
    return price * NOMINAL.get(year, 170.0) / headline_ceiling


def nearest_real(market, year):
    records = REAL.get(market, {})
    if not records:
        return None, {}
    real_year = min(records, key=lambda y: (abs(y - year), -y))
    return real_year, records[real_year]


def run_report(run_dir):
    run_dir = Path(run_dir)
    rows, problems, previous_bank = [], [], None
    for status_path in sorted(run_dir.glob("[0-9][0-9][0-9][0-9]/status.json")):
        status = json.loads(status_path.read_text(encoding="utf-8"))
        year = int(status["year"])
        if not status.get("cleared"):
            problems.append(f"{year}: not cleared ({status.get('status')})")
            continue
        if previous_bank is None:  # first year: the starting bank, if the run was given one
            previous_bank = status.get("bank_before", {})
        accounts = pd.read_csv(status_path.parent / "credits_node_year.csv")
        accounts = accounts[accounts["market_active"]]
        for market, ledger in status["market_ledgers"].items():
            mine = accounts[accounts["market_id"].eq(market)]
            bought = mine["credits_bought"].sum()
            covered = (ledger["bank_surrendered"] + ledger["current_credits_surrendered"]
                       + ledger.get("offsets_used", 0.0) + ledger["residual_excess_demand"])
            if abs(bought - covered) > 1e-3:
                problems.append(f"{year} {market}: ledger does not add up ({bought:.0f} vs {covered:.0f})")
            if abs(ledger["bank_available"] - sum(previous_bank.get(market, {}).values())) > 1e-3:
                problems.append(f"{year} {market}: bank carried from the previous year does not match")
            real_year, real = nearest_real(market, year)
            rows.append({
                "year": year, "market": market, "status": status["market_statuses"][market],
                "price": round(status["market_prices"][market], 2),
                "price_dollars_of_year": round(dollars_of_year(status["market_prices"][market], year, status["headline_price_ceiling"]), 2),
                "obligation_M": round(bought / 1e6, 2),
                "own_credits_M": round(mine["surplus_credits_generated"].sum() / 1e6, 2),
                "offsets_M": round(ledger.get("offsets_used", 0.0) / 1e6, 2),
                "to_fund_M": round(ledger["residual_excess_demand"] / 1e6, 2),
                "real_year": real_year,
                "real_obligation": real.get("obligation"), "real_own_credits": real.get("own_credits"),
                "real_offsets": real.get("offsets"), "real_to_fund": real.get("to_fund"),
                "real_price": real.get("price"),
            })
        previous_bank = status.get("bank_after", {})
        checkpoint = status.get("checkpoint")
        if checkpoint and Path(checkpoint).exists():
            digest = _file_sha256(Path(checkpoint))  # chunked: checkpoints are 1-2 GB
            if digest != status.get("checkpoint_sha256"):
                problems.append(f"{year}: checkpoint hash does not match")
        elif checkpoint:
            problems.append(f"{year}: checkpoint file not found (moved?) {checkpoint}")
    table = pd.DataFrame(rows)
    table.to_csv(run_dir / "validation_report.csv", index=False)
    lines = [f"# Validation report: {run_dir.name}", "",
             "Checks: " + ("all ledgers, bank carries and checkpoint hashes pass." if not problems else f"{len(problems)} problem(s):"),
             *[f"- {problem}" for problem in problems], "",
             "Model against the nearest real year (million tCO2e). price = model dollars; price_dollars_of_year = the same",
             "price in dollars of that year, comparable with the real price ($/t). Real records: Alberta TIER",
             "compliance workshop 2025 and 2025 compliance summary; Ontario EPS aggregated compliance data; ICAP Saskatchewan OBPS;",
             "NB OBPS annual report 2021-2023.", ""]
    if not table.empty:
        shown = table.fillna("")
        header = list(shown.columns)
        lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
        lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    (run_dir / "validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table, problems


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        table, problems = run_report(folder)
        print(f"{folder}: {len(table)} market-years, {len(problems)} problem(s)")
        for problem in problems:
            print("  -", problem)
