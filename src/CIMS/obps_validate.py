"""Validate accepted outputs from a rolling OBPS market run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd


SUMMARY_COLUMNS = (
    "credits_bought",
    "surplus_credits_generated",
    "credits_sold",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _close(left: float, right: float, tolerance: float = 1e-6) -> bool:
    return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=tolerance)


def _checkpoint_path(raw_path: str, workspace: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else workspace / path


def validate_year(
    root: str | Path,
    year: int,
    *,
    check_checkpoint_hash: bool = True,
    workspace: str | Path | None = None,
) -> list[str]:
    """Return validation errors for one accepted rolling year."""
    root = Path(root)
    workspace = Path(workspace or Path.cwd())
    year_dir = root / str(year)
    errors: list[str] = []

    required = {
        "status": year_dir / "status.json",
        "accounts": year_dir / "credits_node_year.csv",
        "market": year_dir / "market_summary.csv",
        "province": year_dir / "province_summary.csv",
    }
    missing = [label for label, path in required.items() if not path.is_file()]
    if missing:
        return [f"{year}: missing {', '.join(missing)}"]

    status = json.loads(required["status"].read_text(encoding="utf-8"))
    accounts = pd.read_csv(required["accounts"], low_memory=False)
    market_frame = pd.read_csv(required["market"], low_memory=False)
    provinces = pd.read_csv(required["province"], low_memory=False)

    if status.get("year") != year:
        errors.append(f"{year}: status year is {status.get('year')}")
    if not status.get("cleared"):
        errors.append(f"{year}: status is not cleared")
    if (year_dir / "pause_status.json").exists():
        errors.append(f"{year}: cleared year retains stale pause_status.json")
    if len(market_frame) != 1:
        errors.append(f"{year}: market summary has {len(market_frame)} rows")
        return errors
    market = market_frame.iloc[0]
    if int(market["year"]) != year:
        errors.append(f"{year}: market summary year is {market['year']}")
    if set(pd.to_numeric(accounts["year"], errors="coerce").dropna().astype(int)) != {year}:
        errors.append(f"{year}: account rows contain another year")
    if set(pd.to_numeric(provinces["year"], errors="coerce").dropna().astype(int)) != {year}:
        errors.append(f"{year}: province rows contain another year")

    active = accounts[accounts["market_active"].astype(bool)]
    bad_accounts = active[active["account_status"].ne("OK")]
    if not bad_accounts.empty:
        errors.append(f"{year}: {len(bad_accounts)} active accounts are not OK")
    if int(market["problem_accounts"]) != 0 or not bool(market["accounts_complete"]):
        errors.append(f"{year}: market summary reports incomplete accounts")

    for column in SUMMARY_COLUMNS:
        account_total = accounts[column].sum(min_count=1)
        province_total = provinces[column].sum(min_count=1)
        market_total = market[column]
        if not _close(account_total, market_total):
            errors.append(f"{year}: account {column} total does not match market")
        if not _close(province_total, market_total):
            errors.append(f"{year}: province {column} total does not match market")

    bought = float(market["credits_bought"])
    generated = float(market["surplus_credits_generated"])
    sold = float(market["credits_sold"])
    if not _close(generated, sold):
        errors.append(f"{year}: credits_sold is not generated surplus")
    if not _close(float(market["net_bought_minus_sold"]), bought - sold):
        errors.append(f"{year}: net credit identity fails")
    # Banked vintages surrendered this year add to supply.
    supply = generated + float(market.get("bank_available", 0.0) or 0.0)
    if not _close(float(market["credits_transacted"]), min(bought, supply)):
        errors.append(f"{year}: transacted-credit identity fails")
    if not _close(float(market["unused_surplus_credits"]), max(supply - bought, 0.0)):
        errors.append(f"{year}: unused-surplus identity fails")
    if "bank_surrendered" in status and not _close(
        status["bank_surrendered"]
        + status["current_credits_surrendered"]
        + status["residual_excess_demand"],
        bought,
    ):
        errors.append(f"{year}: bank ledger does not account for credits needed")
    if not _close(float(status["credits_transacted"]), float(market["credits_transacted"])):
        errors.append(f"{year}: status and market transacted credits differ")

    backstop = bool(status.get("backstop_active"))
    if bool(market["backstop_active"]) != backstop:
        errors.append(f"{year}: status and market backstop flags differ")
    if backstop:
        expected_volume = max(bought - supply, 0.0)
        ceiling = float(status["headline_price_ceiling"])
        if not _close(status["market_price"], ceiling):
            errors.append(f"{year}: backstop price is not the ceiling")
        if not _close(status["backstop_volume"], expected_volume):
            errors.append(f"{year}: backstop volume identity fails")
        if not _close(status["backstop_unit_price"], ceiling):
            errors.append(f"{year}: backstop unit price is not the ceiling")
        if not _close(status["backstop_payment"], expected_volume * ceiling, 0.01):
            errors.append(f"{year}: backstop payment identity fails")
        for key in ("backstop_volume", "backstop_unit_price", "backstop_payment"):
            if not _close(status[key], market[key], 0.01):
                errors.append(f"{year}: status and market {key} differ")
    else:
        imbalance = abs(bought - supply) / max(bought, supply)
        at_floor = status.get("status") == "CLEARED_AT_FLOOR"
        if not at_floor and imbalance > float(status["imbalance_tolerance"]):
            errors.append(f"{year}: interior market does not meet imbalance tolerance")
        if at_floor and not _close(status["market_price"], status["price_floor"]):
            errors.append(f"{year}: floor-cleared market is not at the price floor")
        for key in ("backstop_volume", "backstop_payment"):
            if not _close(status.get(key, 0.0), 0.0):
                errors.append(f"{year}: inactive backstop has non-zero {key}")
            if not _close(market.get(key, 0.0), 0.0):
                errors.append(f"{year}: market has non-zero inactive {key}")

    checkpoint_value = status.get("checkpoint")
    checkpoint_hash = status.get("checkpoint_sha256")
    if not checkpoint_value or not checkpoint_hash:
        errors.append(f"{year}: checkpoint metadata is missing")
    else:
        checkpoint = _checkpoint_path(checkpoint_value, workspace)
        if not checkpoint.is_file():
            errors.append(f"{year}: checkpoint file is missing: {checkpoint}")
        elif check_checkpoint_hash and _sha256(checkpoint) != checkpoint_hash:
            errors.append(f"{year}: checkpoint SHA-256 does not match status")

    return errors


def validate_run(
    root: str | Path,
    years: list[int],
    *,
    check_checkpoint_hash: bool = True,
    workspace: str | Path | None = None,
) -> list[str]:
    """Return all validation errors for requested rolling years."""
    errors: list[str] = []
    for year in years:
        errors.extend(
            validate_year(
                root,
                year,
                check_checkpoint_hash=check_checkpoint_hash,
                workspace=workspace,
            )
        )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--years", nargs="+", type=int, required=True)
    parser.add_argument("--skip-checkpoint-hash", action="store_true")
    arguments = parser.parse_args()
    errors = validate_run(
        arguments.root,
        arguments.years,
        check_checkpoint_hash=not arguments.skip_checkpoint_hash,
    )
    if errors:
        print("FAIL")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"PASS: {', '.join(map(str, arguments.years))}")


if __name__ == "__main__":
    main()
