"""Credit accounts of the solved year 2020 from a 2020 checkpoint (no CIMS solve).

Usage: python tools/obps_accounts_2020.py <checkpoint_2020_*.pkl> <out.csv>

The output is the input of tools/build_obps_calibration_inputs.py (legal benchmarks, no overrides).
"""
import sys
from pathlib import Path

from CIMS.obps import load_activity_units
from CIMS.obps_baseline import LOCAL_OBPS_PATH, MODEL_PATH, market_benchmarks
from CIMS.obps_market import load_checkpoint_frozen, model_year_accounts

if __name__ == "__main__":
    checkpoint, out = sys.argv[1:3]
    benchmarks = market_benchmarks(LOCAL_OBPS_PATH)
    model = load_checkpoint_frozen(Path(checkpoint).read_bytes())
    accounts = model_year_accounts(model, 2020, benchmarks, load_activity_units(MODEL_PATH, benchmarks["bench_node"]))
    accounts.to_csv(out, index=False)
    active = accounts[accounts["market_active"]]
    print(f"{out}: {len(active)} accounts, emissions {active['actual_emissions'].sum() / 1e6:.1f} Mt, "
          f"bought {active['credits_bought'].sum() / 1e6:.1f} M, generated {active['surplus_credits_generated'].sum() / 1e6:.1f} M")
