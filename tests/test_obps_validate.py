import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from CIMS.obps_validate import validate_year


def _accepted_year(tmp_path: Path):
    year = 2025
    root = tmp_path / "rolling"
    year_dir = root / str(year)
    year_dir.mkdir(parents=True)
    checkpoint = root / "checkpoint.pkl"
    checkpoint.write_bytes(b"checkpoint")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    accounts = pd.DataFrame(
        {
            "year": [year, year],
            "market_active": [True, True],
            "account_status": ["OK", "OK"],
            "credits_bought": [10.0, 0.0],
            "surplus_credits_generated": [0.0, 6.0],
            "credits_sold": [0.0, 6.0],
        }
    )
    provinces = pd.DataFrame(
        {
            "year": [year],
            "credits_bought": [10.0],
            "surplus_credits_generated": [6.0],
            "credits_sold": [6.0],
        }
    )
    market = pd.DataFrame(
        {
            "year": [year],
            "problem_accounts": [0],
            "accounts_complete": [True],
            "credits_bought": [10.0],
            "surplus_credits_generated": [6.0],
            "credits_sold": [6.0],
            "net_bought_minus_sold": [4.0],
            "imbalance_ratio": [0.4],
            "credits_transacted": [6.0],
            "unused_surplus_credits": [0.0],
            "backstop_active": [True],
            "backstop_volume": [4.0],
            "backstop_unit_price": [50.0],
            "backstop_payment": [200.0],
        }
    )
    accounts.to_csv(year_dir / "credits_node_year.csv", index=False)
    provinces.to_csv(year_dir / "province_summary.csv", index=False)
    market.to_csv(year_dir / "market_summary.csv", index=False)
    status = {
        "year": year,
        "cleared": True,
        "credits_transacted": 6.0,
        "market_price": 50.0,
        "headline_price_ceiling": 50.0,
        "imbalance_tolerance": 0.01,
        "backstop_active": True,
        "backstop_volume": 4.0,
        "backstop_unit_price": 50.0,
        "backstop_payment": 200.0,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest,
    }
    (year_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
    return root, year, checkpoint


class ObpsValidationTest(unittest.TestCase):
    def test_accepts_consistent_backstop_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root, year, _ = _accepted_year(Path(directory))
            self.assertEqual(validate_year(root, year), [])

    def test_detects_checkpoint_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root, year, checkpoint = _accepted_year(Path(directory))
            checkpoint.write_bytes(b"changed")
            self.assertIn("checkpoint SHA-256", " ".join(validate_year(root, year)))


if __name__ == "__main__":
    unittest.main()
