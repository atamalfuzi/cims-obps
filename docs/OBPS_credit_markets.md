# OBPS credit markets in CIMS

This branch adds output-based pricing systems (OBPS) and their credit markets to CIMS. Each
province can have its own market, or share one with other provinces. CIMS finds one credit
price per market for each model year, and each market keeps its own bank of saved credits.

## What it adds

| Part | Files |
|---|---|
| Credit accounting (allocated permits, emissions, credits bought and generated) | `src/CIMS/obps.py`, `src/CIMS/obps_market.py` |
| One-year solve from a saved model, price search, bank, offsets, backstop | `src/CIMS/obps_market.py` |
| Several markets solved together, rolling year by year from 2025 to 2050 | `src/CIMS/obps_multimarket.py` |
| Local inputs and the 2020 starting model (checkpoint) | `src/CIMS/obps_baseline.py` |
| Checks of a finished run | `tools/obps_validation_report.py`. `src/CIMS/obps_validate.py` checks runs of the single national solve (`obps_baseline roll`) and fails on multi-market runs |
| Rerun of an accepted year without the free allocation | `src/CIMS/obps_allocation_effect.py` |
| Builders of the calibration inputs | `tools/build_obps_calibration_inputs.py`, `tools/build_ghgrp_coverage_table.py`, `tools/build_generation_mix_from_cer.py`, `tools/obps_accounts_2020.py`, `tools/correct_obps_benchmarks_sor2019_266.py` |
| Market maps, scenario files, what-if inputs | `data/obps_markets/`, `data/obps_scenarios/`, `data/obps_whatif/` |
| Tests | `tests/test_obps*.py`, `tests/test_segmented_run.py` |

Changes to the core model:

- `model.py`: `run()` can stop after a given year and continue later (`stop_after`, `start_year`),
  raise on non-convergence, and damp market shares and prices. It keeps convergence records by year.
  With the default arguments it behaves as before.
- `stock_allocation.py`: market-share damping and a fixed generation mix. Both are off by default.
- `lcc_calculation.py`: the technology cost now subtracts the output subsidy (benchmark x tax) of a
  technology that has its own benchmark. Only the OBPS code sets technology benchmarks
  (electricity), so other runs are unchanged.
- `vintage_weighting.py`: **changes every run.** A stock is now treated as empty only when it is
  zero or below, or when its vintages do not add up to the total (within 1%). The old rule used a
  fixed cutoff of 0.001, which did not suit all service units and made some years cycle without
  converging. Please review this change on its own.

## How a year is solved

1. Load the saved model of the previous year (the 2020 checkpoint for 2025).
2. Give every market a trial price. CIMS solves the year with that price on all covered emissions,
   and with the free allocation (benchmark x output) returned through the product price.
3. Count each account's credits: bought = emissions above its allocation, generated = allocation
   above its emissions.
4. Supply in each market = generated credits + usable saved credits + offsets. If supply and need
   differ by more than 1%, each market moves its price and the year is solved again.
5. A market at its fund price (ceiling) pays the rest to the fund. A market with spare credits at
   its floor saves them in its bank.
6. The year is accepted only when every market is settled in the same trial. The model is saved and
   the next year starts from it.

## How to rerun the final runs

From the repository root, with `PYTHONPATH=src`:

```
python -m CIMS.obps_baseline prepare
python -m CIMS.obps_baseline checkpoint --calibrated --met-coal --local-carbon-tax --generation-mix data/obps_whatif/generation_mix_cer2026_current_measures.csv --max-model-iterations 30 --market-share-relaxation 0.5
python tools/obps_accounts_2020.py <checkpoint_2020_*.pkl> <accounts_2020.csv>
python tools/build_obps_calibration_inputs.py <accounts_2020.csv> <GHGRP table> provincial metcoal
python -m CIMS.obps_multimarket @data/obps_scenarios/current_systems_2020dollars.args
python tools/obps_validation_report.py results/obps/multimarket/current_systems_2020dollars
```

- `prepare` writes local copies of the policy and model inputs under
  `data/model_inputs/policies/obps_local/`. The source files are not changed.
- Put the new checkpoint name in the `--checkpoint` line of the scenario file, and use a new
  `--output-dir`. A run folder reuses its accepted years without checking which checkpoint they
  started from.
- The calibration step is needed only if the 2020 accounts change. The committed `*_metcoal.csv`
  files come from the final 2020 checkpoint.
- One year takes about 20-40 minutes and needs about 8 GB of memory. A full run (2025-2050) takes
  about 3-4 hours. Running the same command again reuses accepted years.
- `data/obps_scenarios/README.md` lists every scenario file and the switches (banking, terminal
  bank, seed prices, quick tests to 2030).

## Main assumptions

- All prices are in 2020 dollars, the CIMS dollar year: consumer price index to 2025 (+19.9%), then
  2% a year. This replaces the policy files' own conversion (`rebase_tax_path`,
  `prepare_local_carbon_tax`).
- Coverage is the facilities above each system's threshold, from GHGRP 2020 (`coverage_shares_*`).
- Benchmarks follow each province's own rule where one exists (Alberta TIER and the Canada-Alberta
  agreement, Ontario EPS, BC, Saskatchewan, New Brunswick, Nova Scotia, Newfoundland); otherwise
  federal stringency x the model's national 2020 intensity (`build_obps_calibration_inputs.py`).
  Quebec uses the national average, since its own allocation is set per facility.
- Electricity has a fixed generation mix (CER Energy Future 2026, Current Measures) and
  fuel-specific output standards.
- A credit is usable in its own model year and the next (5-year life), oldest first. Leftover
  credits are reported after 2050.
- Mining pays its market's price; only potash has credit accounts.
- Metallurgical coal has an emission factor of 94.6 kg CO2/GJ (IPCC default, a placeholder).
- Demand does not respond to price (all elasticities are 0).
- Rules after 2030 are mostly not published, so most are held flat. Results after 2030 are
  scenarios, not forecasts.

## Known limits

- The model reads the inputs in `data/model_inputs/` and does not use currency conversion
  (`target_units`). The reference scenario now reads `data/new_model_inputs/` with conversion to
  2020 CAD; moving the OBPS runs to those inputs is the next step.
- The OBPS conversion of 2020-2025 uses the consumer price index; CIMS converts costs with the GDP
  deflator. Using the same index would change prices after 2020 by a few percent.
- The rewritten tax rows keep the unit `$/tCO2e`. With currency conversion on, the validator warns
  on them (no `YYYY_CCC` prefix) and conversion skips them, which is correct because they are already
  in 2020 dollars. Labelling them `2020_CAD/tCO2e` would remove the warning.
- One account per province and sector: within a sector, facilities cannot trade with each other
  (Ontario uses two plant groups as a test).
- Ontario steel, Saskatchewan and New Brunswick owe more or less than their real records; see the
  validation reports.
