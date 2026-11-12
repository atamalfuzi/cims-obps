# OBPS run scenarios

Each `.args` file holds the full argument list of one run. From the repository root, with
`PYTHONPATH=src`:

    python -m CIMS.obps_multimarket @data/obps_scenarios/current_systems_2020dollars.args

| File | Market map |
|---|---|
| `current_systems_2020dollars.args` | Today's systems: one market per provincial system; Manitoba and PEI share the federal OBPS. |
| `national_2020dollars.args` | One national market. A comparison case. |

Build the inputs and the 2020 checkpoint first (`docs/OBPS_credit_markets.md`), then put the
checkpoint in the `--checkpoint` line.

- To rerun or resume, run the same command again. Accepted years in the output folder are reused
  as they are and the run continues from the last one. It does not check that those years started
  from the same 2020 checkpoint, so use a new `--output-dir` after building a new checkpoint.
- For a quick test of 2025 and 2030 only (about 1 hour per map), add arguments after the file;
  later arguments win:

      python -m CIMS.obps_multimarket @data/obps_scenarios/current_systems_2020dollars.args --stop-year 2030 --output-dir results/obps/multimarket/test_<name>

- Credit life is set with `--banking fifo-5yr` (default: a credit is usable in its own model year
  and the next, oldest first), `--banking no-expiry`, or `--banking none`. After 2050:
  `--terminal-bank report` (default) or `--terminal-bank write-off`. Use a new `--output-dir` for
  each switch.
- `--seed-run <folder>` starts each year's search from that run's accepted prices. It saves trials;
  a year is still accepted only when every market settles within 1%.
- CIMS gives identical results for identical inputs and code.
- The model of the last year (2050) is not saved; add `--save-final-checkpoint` if it is needed.
- Check a finished run: `python tools/obps_validation_report.py results/obps/multimarket/<run>`.
