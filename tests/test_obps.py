import tempfile
import unittest
import weakref
import json
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pandas as pd

from CIMS.obps import audit_benchmark_semantics, run_postprocess
from CIMS.obps_baseline import (
    HVAC_STEAM_CAP_PATH,
    MET_COAL_BRANCH,
    SECTORS,
    _file_sha256,
    _load_imported_trials,
    _run_configuration_id,
    _select_market_seed,
    prepare_local_forestry_inputs,
    prepare_local_market_settings,
    prepare_local_fuel_inputs,
    prepare_local_obps_inputs,
    rebase_tax_path,
)
from CIMS.obps_market import (
    apply_candidate_policy_files,
    clear_market,
    load_tax_targets,
    model_year_accounts,
    settle_bank,
    usable_bank,
)
from CIMS.utils.parameter import list as PARAM


class ObpsAccountingTest(unittest.TestCase):
    def test_imported_trials_require_matching_non_search_configuration(self):
        settings = {
            "equilibrium_threshold": 0.05,
            "imbalance_tolerance": 0.01,
            "max_model_iterations": 30,
            "market_share_relaxation": 0.3,
            "price_relaxation": 1.0,
            "price_floor": 0.0,
            "vintage_weighting": "component_consistency_v1",
            "electricity_subsidy_method": "TECHNOLOGY_OUTPUT_BENCHMARK_V1",
            "facility_emissions_method": "EMISSIONS_V1",
            "hvac_steam_cap_sha256": "cap-hash",
            "mining_treatment": "EXCLUDED_FROM_V1_MARKET",
            "allow_backstop": True,
            "ceiling_first": False,
            "probe_count": 5,
            "market_search_method": "SEARCH_V2",
            "solver_retry_method": "RETRY_V1",
            "initial_market_price": 38.0,
        }
        source_settings = {**settings, "market_search_method": "SEARCH_V1"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.pkl"
            checkpoint.write_bytes(b"checkpoint")
            trials = pd.DataFrame(
                [{"trial": 1, "model_converged": True, "year": 2045}]
            )
            trials_path = root / "trials.csv"
            trials.to_csv(trials_path, index=False)
            configuration_id = _run_configuration_id(**source_settings)
            (root / "status.json").write_text(
                json.dumps(
                    {
                        "year": 2045,
                        "status": "PAUSED_BETWEEN_CANDIDATES",
                        "cleared": False,
                        "trial_count": 1,
                        "headline_price_ceiling": 55.0,
                        "imbalance_tolerance": 0.01,
                        "max_model_iterations": 30,
                        "market_share_relaxation": 0.3,
                        "price_relaxation": 1.0,
                        "price_floor": 0.0,
                        "seed_price": 38.0,
                        "electricity_subsidy_method": "TECHNOLOGY_OUTPUT_BENCHMARK_V1",
                        "facility_emissions_method": "EMISSIONS_V1",
                        "mining_treatment": "EXCLUDED_FROM_V1_MARKET",
                        "solver_retry_method": "RETRY_V1",
                        "input_checkpoint_sha256": _file_sha256(checkpoint),
                        "run_configuration_id": configuration_id,
                        "market_search_method": "SEARCH_V1",
                    }
                ),
                encoding="utf-8",
            )
            (root / "pause_status.json").write_text(
                json.dumps(
                    {
                        "year": 2045,
                        "status": "PAUSED_BETWEEN_CANDIDATES",
                        "checkpoint_created": False,
                        "completed_trial_count": 1,
                        "all_completed_trials_converged": True,
                        "allow_backstop": True,
                        "ceiling_first": False,
                        "probe_count": 5,
                        "headline_price_ceiling": 55.0,
                        "seed_price": 38.0,
                        "run_configuration_id": configuration_id,
                        "input_checkpoint_sha256": _file_sha256(checkpoint),
                        "resume_checkpoint": str(checkpoint.resolve()),
                    }
                ),
                encoding="utf-8",
            )

            imported, metadata = _load_imported_trials(
                trials_path,
                year=2045,
                checkpoint_path=checkpoint,
                checkpoint_sha256=_file_sha256(checkpoint),
                run_settings=settings,
                headline_price_ceiling=55.0,
                seed_price=38.0,
            )
            self.assertEqual(len(imported), 1)
            self.assertEqual(metadata["imported_market_search_method"], "SEARCH_V1")

            settings["allow_backstop"] = False
            with self.assertRaisesRegex(ValueError, "incompatible"):
                _load_imported_trials(
                    trials_path,
                    year=2045,
                    checkpoint_path=checkpoint,
                    checkpoint_sha256=_file_sha256(checkpoint),
                    run_settings=settings,
                    headline_price_ceiling=55.0,
                    seed_price=38.0,
                )

    def test_rolling_seed_uses_the_previous_accepted_market_price(self):
        statuses = [
            {"year": 2035, "cleared": True, "market_price": 42.0},
            {"year": 2040, "cleared": True, "market_price": 38.114393},
        ]

        self.assertEqual(
            _select_market_seed(statuses, 2045, 2045, None, 0.0, 55.579408),
            38.114393,
        )
        self.assertEqual(
            _select_market_seed(statuses, 2045, 2045, 30.0, 0.0, 55.579408),
            30.0,
        )
        self.assertEqual(
            _select_market_seed(statuses, 2050, 2045, None, 0.0, 35.0),
            35.0,
        )
        with self.assertRaisesRegex(ValueError, "within the year's price bounds"):
            _select_market_seed(statuses, 2045, 2045, 60.0, 0.0, 55.579408)

    def test_rolling_run_carries_the_accepted_model_into_the_next_year(self):
        import CIMS.obps_baseline as baseline

        class SolvedModel:
            def save_model(self, path, save_changes=False):
                Path(path).write_bytes(b"solved")

        built_from = []

        class RecordingYearModel:
            def __init__(self, checkpoint, year):
                built_from.append((year, checkpoint))

        credits = {2045: (100.0, 110.0), 2050: (100.0, 105.0)}  # needed, generated
        banks_offered = []

        def cleared(year_model, year, *_args, bank_available=0.0, **_kwargs):
            banks_offered.append(bank_available)
            needed, generated = credits[year]
            summary = pd.DataFrame(
                [{"year": year, "credits_bought": needed, "surplus_credits_generated": generated}]
            )
            return {
                "status": "CLEARED", "cleared": True, "market_price": 40.0,
                "best_price": 40.0, "best_imbalance_ratio": 0.0,
                "trials": pd.DataFrame([{"trial": 1}]), "diagnostic_accounts": None,
                "backstop_active": False, "backstop_volume": 0.0,
                "backstop_unit_price": None, "backstop_payment": 0.0,
                "credits_transacted": 1.0, "final_bracket": None, "next_price": None,
                "accounts": summary, "market_summary": summary,
                "province_summary": summary, "model": models[year],
            }

        models = {2045: SolvedModel(), 2050: SolvedModel()}
        targets = pd.DataFrame([{"base_tax": 55.0}])
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            baseline,
            audit_local_obps_inputs=lambda: (None, pd.DataFrame()),
            market_benchmarks=lambda *_: pd.DataFrame({"bench_node": []}),
            load_activity_units=lambda *_: {},
            load_tax_targets=lambda *_args, **_kwargs: targets,
            ReusableYearModel=RecordingYearModel,
            clear_market=cleared,
            _compact_checkpoint_model=lambda model: model,
        ):
            checkpoint = Path(directory) / "checkpoint_2040.pkl"
            checkpoint.write_bytes(b"accepted-2040")
            baseline.run_rolling_market(
                checkpoint, output_dir=Path(directory) / "out", years=[2045, 2050]
            )

            status_2050 = json.loads(
                (Path(directory) / "out" / "2050" / "status.json").read_text(encoding="utf-8")
            )

        self.assertEqual(built_from, [(2045, b"accepted-2040"), (2050, models[2045])])
        # 2045's 10 unused credits are offered in 2050, surrendered first, and 2050's 15 remain.
        self.assertEqual(banks_offered, [0.0, 10.0])
        self.assertEqual(status_2050["bank_surrendered"], 10.0)
        self.assertEqual(status_2050["bank_after"], {"2050": 15.0})

    def test_bank_uses_oldest_vintage_first_and_expires_after_one_step(self):
        ledger = settle_bank({2040: 5.0, 2045: 20.0}, 2050, "fifo-5yr", 30.0, 40.0, next_year=2055)
        # 2040 is past its t+5 window in 2050; 2045 is surrendered first, then 10 of 2050's 40.
        self.assertEqual(usable_bank({2040: 5.0, 2045: 20.0}, 2050, "fifo-5yr"), {2045: 20.0})
        self.assertEqual(ledger["bank_surrendered"], 20.0)
        self.assertEqual(ledger["current_credits_surrendered"], 10.0)
        self.assertEqual(ledger["bank_after"], {2050: 30.0})
        self.assertEqual(ledger["residual_excess_demand"], 0.0)

        short = settle_bank({2045: 5.0}, 2050, "fifo-5yr", 30.0, 20.0, next_year=2055)
        self.assertEqual(short["residual_excess_demand"], 5.0)
        self.assertEqual(short["bank_after"], {})

        unused_old = settle_bank({2045: 5.0}, 2050, "fifo-5yr", 0.0, 3.0, next_year=2055)
        self.assertEqual(unused_old["credits_expired"], 5.0)
        self.assertEqual(unused_old["bank_after"], {2050: 3.0})

    def test_bank_switches_and_terminal_treatment(self):
        no_expiry = settle_bank({2040: 5.0}, 2050, "no-expiry", 0.0, 3.0, next_year=2055)
        self.assertEqual(no_expiry["bank_after"], {2040: 5.0, 2050: 3.0})

        none = settle_bank({2045: 5.0}, 2050, "none", 1.0, 3.0, next_year=2055)
        self.assertEqual(none["bank_available"], 0.0)
        self.assertEqual(none["credits_expired"], 2.0)
        self.assertEqual(none["bank_after"], {})

        final = settle_bank({2045: 5.0}, 2050, "fifo-5yr", 2.0, 3.0, next_year=None)
        self.assertEqual(final["bank_after"], {2045: 3.0, 2050: 3.0})
        written_off = settle_bank(
            {2045: 5.0}, 2050, "fifo-5yr", 2.0, 3.0, next_year=None, terminal_bank="write-off"
        )
        self.assertEqual(written_off["bank_written_off"], 6.0)
        self.assertEqual(written_off["bank_after"], {})

    def test_shortfall_beyond_the_ceiling_goes_straight_to_the_backstop(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, 50.0 - 0.1 * price, year=2030)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint", 2030, pd.DataFrame(), pd.DataFrame(), {},
                price_ceiling=100.0, imbalance_tolerance=0.01, seed_price=60.0,
                allow_backstop=True,
            )

        self.assertEqual(result["status"], "CLEARED_WITH_BACKSTOP")
        # Seed, one half-step, then the ceiling once the trend puts the root above it.
        self.assertEqual(list(result["trials"]["market_price"]), [60.0, 80.0, 100.0])

    def test_banked_surplus_left_at_the_floor_is_accepted(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, -5.0 - price, year=2050)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint", 2050, pd.DataFrame(), pd.DataFrame(), {},
                price_ceiling=45.0, imbalance_tolerance=0.01, seed_price=2.0,
                bank_available=1.0, accept_floor_surplus=True,
            )

        self.assertEqual(result["status"], "CLEARED_AT_FLOOR")
        self.assertEqual(result["market_price"], 0.0)
        # Seed, one half-step, then the floor once the trend puts the root below it.
        self.assertEqual(list(result["trials"]["market_price"]), [2.0, 1.0, 0.0])
        self.assertEqual(result["trials"].iloc[-1]["bank_available"], 1.0)

    def test_supplied_hvac_steam_cap_is_narrowly_scoped(self):
        policy = pd.read_csv(HVAC_STEAM_CAP_PATH)

        self.assertEqual(len(policy), 4)
        self.assertEqual(set(policy["Region"]), {"ON"})
        self.assertEqual(set(policy["Sector"]), {"Metal Smelting"})
        self.assertEqual(set(policy["Technology"]), {"Space heat steam"})
        self.assertEqual(
            set(policy["Parameter"]),
            {PARAM.market_share_new_max, PARAM.retrofit_new_max},
        )
        self.assertEqual(set(policy["Year"]), {2045, 2050})
        self.assertEqual(set(policy["Value"]), {0})

    @staticmethod
    def candidate_result(price, signed_imbalance, year=2025):
        bought = 100.0 + max(signed_imbalance, 0.0)
        sold = 100.0 + max(-signed_imbalance, 0.0)
        summary = pd.DataFrame(
            [
                {
                    "year": year,
                    "market_active": True,
                    "accounts_complete": True,
                    "credits_bought": bought,
                    "credits_sold": sold,
                }
            ]
        )
        return {
            "model": f"model-at-{price}",
            "accounts": pd.DataFrame([{"year": year}]),
            "market_summary": summary,
            "province_summary": summary.copy(),
        }

    def test_market_search_brackets_and_clears_without_accepting_near_misses(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, 74.0 - 2.0 * price)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
            )

        self.assertEqual(result["status"], "CLEARED")
        self.assertEqual(result["market_price"], 37.5)
        self.assertEqual(result["model"], "model-at-37.5")
        self.assertEqual(len(result["trials"]), 6)
        self.assertTrue(result["trials"].iloc[-1]["accepted"])

    def test_market_search_reports_non_monotonic_and_ceiling_binding_responses(self):
        responses = {0.0: 100.0, 25.0: 50.0, 50.0: 80.0, 75.0: 20.0, 100.0: 10.0}

        with patch(
            "CIMS.obps_market.evaluate_candidate",
            side_effect=lambda _checkpoint, price, *_args, **_kwargs: self.candidate_result(
                price, responses[price]
            ),
        ):
            non_monotonic = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
            )
        self.assertEqual(non_monotonic["status"], "NON_MONOTONIC")
        self.assertFalse(non_monotonic["cleared"])
        self.assertIsNone(non_monotonic["model"])

        with patch(
            "CIMS.obps_market.evaluate_candidate",
            side_effect=lambda _checkpoint, price, *_args, **_kwargs: self.candidate_result(
                price, 100.0 - price / 10
            ),
        ):
            ceiling_binding = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
            )
        self.assertEqual(ceiling_binding["status"], "CEILING_BINDING")
        self.assertFalse(ceiling_binding["cleared"])

        with patch(
            "CIMS.obps_market.evaluate_candidate",
            side_effect=lambda _checkpoint, price, *_args, **_kwargs: self.candidate_result(
                price, 100.0 - price / 10
            ),
        ) as evaluator:
            backstop = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
                probe_count=2,
                allow_backstop=True,
                ceiling_first=True,
            )
        self.assertEqual(backstop["status"], "CLEARED_WITH_BACKSTOP")
        self.assertTrue(backstop["cleared"])
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual(backstop["backstop_volume"], 90.0)
        self.assertEqual(backstop["backstop_payment"], 9000.0)
        self.assertEqual(backstop["credits_transacted"], 100.0)
        self.assertTrue(backstop["market_summary"].iloc[0]["backstop_active"])

        unconverged_result = self.candidate_result(0, 10)
        unconverged_result["model_converged"] = False
        with patch(
            "CIMS.obps_market.evaluate_candidate", return_value=unconverged_result
        ) as evaluator:
            unconverged = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
            )
        self.assertEqual(unconverged["status"], "MODEL_NOT_CONVERGED")
        self.assertEqual(evaluator.call_count, 1)

    def test_market_search_releases_rejected_model_before_next_probe(self):
        class TrialModel:
            pass

        previous_model = [None]

        def candidate(_checkpoint, price, *_args, **_kwargs):
            if previous_model[0] is not None:
                self.assertIsNone(previous_model[0]())
            result = self.candidate_result(price, -10.0 - price)
            result["model"] = TrialModel()
            previous_model[0] = weakref.ref(result["model"])
            return result

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate) as evaluator:
            result = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
            )

        self.assertEqual(result["status"], "FLOOR_BINDING")
        self.assertEqual(evaluator.call_count, 5)
        self.assertIsNone(previous_model[0]())
        self.assertEqual(result["diagnostic_price"], 0.0)
        self.assertEqual(result["diagnostic_accounts"].iloc[0]["year"], 2025)

    def test_market_search_resumes_bracket_with_one_new_candidate(self):
        initial = pd.DataFrame(
            [
                {
                    "trial": 1,
                    "stage": "PROBE",
                    "year": 2025,
                    "market_price": 0.0,
                    "signed_imbalance": 74.0,
                    "imbalance_ratio": 0.43,
                    "market_volume": 174.0,
                    "market_active": True,
                    "model_converged": True,
                    "accepted": False,
                },
                {
                    "trial": 2,
                    "stage": "PROBE",
                    "year": 2025,
                    "market_price": 100.0,
                    "signed_imbalance": -126.0,
                    "imbalance_ratio": 0.56,
                    "market_volume": 226.0,
                    "market_active": True,
                    "model_converged": True,
                    "accepted": False,
                },
            ]
        )

        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, 74.0 - 2.0 * price)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate) as evaluator:
            result = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                probe_count=2,
                initial_trials=initial,
                max_new_trials=1,
            )

        self.assertEqual(result["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertIsNone(result["market_price"])
        self.assertEqual(result["next_price"], 25.0)
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual(len(result["trials"]), 3)

    def test_market_search_can_pause_after_first_probe_and_resume_at_floor(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, 20.0 - price)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate) as evaluator:
            first = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                probe_count=2,
                ceiling_first=True,
                max_new_trials=1,
            )
        self.assertEqual(first["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(first["next_price"], 0.0)
        self.assertEqual(evaluator.call_count, 1)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate) as evaluator:
            second = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                probe_count=2,
                ceiling_first=True,
                initial_trials=first["trials"],
                max_new_trials=1,
            )
        self.assertEqual(second["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(second["next_price"], 50.0)
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual(len(second["trials"]), 2)

    def test_market_search_uses_a_configured_positive_floor(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            return self.candidate_result(price, 20.0 - price)

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint",
                2025,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                price_floor=1,
                imbalance_tolerance=0.001,
                probe_count=2,
                max_new_trials=1,
            )

        self.assertEqual(result["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(result["trials"].iloc[0]["market_price"], 1.0)
        self.assertEqual(result["next_price"], 100.0)

    def test_systematic_2045_search_steps_toward_the_clearing_price(self):
        prices = []

        def candidate(_checkpoint, price, *_args, **_kwargs):
            prices.append(price)
            result = self.candidate_result(price, 10.0 - price, year=2045)
            result["model_converged"] = price >= 5
            return result

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                seed_price=40,
            )

        self.assertEqual(result["status"], "CLEARED")
        self.assertEqual(result["market_price"], 10.0)
        self.assertEqual(prices, [40.0, 20.0, 10.0])
        self.assertTrue(result["trials"]["model_converged"].all())
        self.assertEqual(
            list(result["trials"]["stage"]),
            ["SEED", "DIRECTIONAL_STEP", "SECANT_TRUST_STEP"],
        )

    def test_systematic_search_uses_a_trust_limited_same_side_secant_step(self):
        initial = pd.DataFrame(
            [
                {
                    "trial": 1,
                    "stage": "SEED",
                    "year": 2045,
                    "market_price": 38.114393,
                    "signed_imbalance": -6068067.547083385,
                    "imbalance_ratio": 0.08775347814818625,
                    "market_volume": 69149026.05725154,
                    "market_active": True,
                    "model_converged": True,
                    "accepted": False,
                },
                {
                    "trial": 2,
                    "stage": "SEED",
                    "year": 2045,
                    "market_price": 55.5794083556033,
                    "signed_imbalance": -9083663.496903108,
                    "imbalance_ratio": 0.1297449942191847,
                    "market_volume": 70011668.28492524,
                    "market_active": True,
                    "model_converged": True,
                    "accepted": False,
                },
            ]
        )
        with patch(
            "CIMS.obps_market.evaluate_candidate",
            side_effect=lambda _checkpoint, price, *_args, **_kwargs: self.candidate_result(
                price, -1.0, year=2045
            ),
        ) as evaluator:
            result = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=55.5794083556033,
                imbalance_tolerance=0.01,
                seed_price=38.114393,
                initial_trials=initial,
                max_new_trials=1,
            )

        evaluator.assert_called_once()
        self.assertAlmostEqual(evaluator.call_args.args[1], 9.52859825)

    def test_systematic_search_retries_the_same_price_before_moving(self):
        calls = []

        def candidate(_checkpoint, price, *_args, run_kwargs=None, **_kwargs):
            calls.append((price, run_kwargs.copy()))
            result = self.candidate_result(price, 0.0, year=2045)
            result["model_converged"] = run_kwargs["market_share_relaxation"] == 0.3
            result["timing"] = {"model_iterations": run_kwargs["max_iterations"]}
            return result

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                seed_price=40,
                run_kwargs={"max_iterations": 10, "market_share_relaxation": 0.5},
                retry_run_kwargs=[
                    {"max_iterations": 20, "market_share_relaxation": 0.3}
                ],
            )

        self.assertEqual(result["status"], "CLEARED")
        self.assertEqual([price for price, _ in calls], [40.0, 40.0])
        trial = result["trials"].iloc[0]
        self.assertEqual(trial["solver_attempt_count"], 2)
        attempts = __import__("json").loads(trial["solver_attempts_json"])
        self.assertFalse(attempts[0]["model_converged"])
        self.assertTrue(attempts[1]["model_converged"])

    def test_systematic_search_reports_an_unreachable_clearing_region(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            result = self.candidate_result(price, 2.0 - price, year=2045)
            result["model_converged"] = price >= 5
            return result

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                price_tolerance=1,
                imbalance_tolerance=0.001,
                seed_price=40,
            )

        self.assertEqual(result["status"], "CONVERGENCE_BOUNDARY")
        self.assertFalse(result["cleared"])
        self.assertEqual(result["final_bracket"], (4.25, 5.0))
        self.assertIsNone(result["next_price"])
        self.assertTrue(
            result["trials"].loc[
                result["trials"]["model_converged"], "market_price"
            ].min()
            >= 5
        )

    def test_systematic_search_resumes_after_a_failed_seed(self):
        def candidate(_checkpoint, price, *_args, **_kwargs):
            result = self.candidate_result(price, 10.0 - price, year=2045)
            result["model_converged"] = price >= 5
            return result

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            first = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                seed_price=1,
                max_new_trials=1,
            )
            second = clear_market(
                b"checkpoint",
                2045,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                seed_price=1,
                initial_trials=first["trials"],
                max_new_trials=1,
            )

        self.assertEqual(first["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(first["next_price"], 100.0)
        self.assertFalse(first["trials"].iloc[0]["model_converged"])
        self.assertEqual(second["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(second["next_price"], 50.5)
        self.assertEqual(list(second["trials"]["market_price"]), [1.0, 100.0])

    def test_semantic_audit_rejects_dimensionally_plausible_bad_mappings(self):
        benchmarks = pd.DataFrame(
            [
                [
                    "CIMS.CAN.AB.Natural Gas.Production.Transmission",
                    "AB",
                    "tCO2e/1000m3",
                    True,
                ],
                [
                    "CIMS.CAN.QC.Electricity.Utility Generation.Base Load",
                    "QC",
                    "tCO2e/MWh",
                    True,
                ],
                [
                    "CIMS.CAN.QC.Mining.Final Product.Metal Open Pit",
                    "QC",
                    "tCO2e/t",
                    True,
                ],
                ["CIMS.CAN.AB.Sector.Valid", "AB", "tCO2e/t", True],
            ],
            columns=["bench_node", "prov", "bench_unit", "market_active"],
        )

        problems = audit_benchmark_semantics(benchmarks)

        self.assertEqual(len(problems), 3)
        self.assertEqual(
            set(problems["problem_status"]),
            {
                "ACTIVITY_METRIC_MISMATCH",
                "TECHNOLOGY_SCOPE_MISMATCH",
                "PRODUCT_SCOPE_MISMATCH",
            },
        )

        corrected = benchmarks.copy()
        corrected["year"] = 2025
        corrected["benchmark_intensity"] = [0.00236018, 0.0, 0.60442, 1.0]
        corrected_problems = audit_benchmark_semantics(
            corrected, technology_accounting=True
        )
        self.assertEqual(len(corrected_problems), 1)
        self.assertEqual(
            corrected_problems.iloc[0]["problem_status"], "PRODUCT_SCOPE_MISMATCH"
        )

    def test_electricity_allocation_uses_solved_technology_output_shares(self):
        node = "CIMS.CAN.AB.Electricity.Utility Generation.Base Load"

        class Model:
            graph = nx.DiGraph()
            graph.add_node(
                node,
                **{
                    "2025": {
                        PARAM.technologies: {
                            "Thermal Coal": {},
                            "Natural Gas CC": {},
                            "Hydro Reservoir": {},
                        }
                    }
                }
            )

            def get_param(self, parameter, _node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 1_000.0
                if parameter == PARAM.emissions_total_cumul_net:
                    return 400.0
                if parameter == PARAM.market_share_total:
                    return {
                        "Thermal Coal": 0.5,
                        "Natural Gas CC": 0.25,
                        "Hydro Reservoir": 0.25,
                    }[tech]
                raise AssertionError(parameter)

        benchmarks = pd.DataFrame(
            [
                {
                    "bench_node": node,
                    "prov": "AB",
                    "year": 2025,
                    "benchmark_intensity": 0.0,
                    "bench_unit": "tCO2e/MWh",
                    "denom_unit_raw": "MWh",
                    "benchmark_context": "CO2",
                    "benchmark_sub_context": "Combustion",
                    "market_active": True,
                }
            ]
        )

        account = model_year_accounts(Model(), 2025, benchmarks, {node: "MWh"}).iloc[0]

        self.assertAlmostEqual(account["allocated_permits"], 347.5)
        self.assertAlmostEqual(account["effective_benchmark_intensity"], 0.3475)
        self.assertEqual(
            account["allocation_method"], "ELECTRICITY_TECHNOLOGY_OUTPUT_SHARE"
        )
        self.assertAlmostEqual(account["credits_bought"], 52.5)
        self.assertEqual(
            account["actual_emissions_method"],
            "ATTRIBUTED_PROCESS_COMBUSTION_ONCE_FLOORED_AT_ZERO_"
            "EXCLUDES_EXTERNAL_ELECTRICITY_PROCESS",
        )

    def test_electricity_uniform_rate_credits_all_generation(self):
        node = "CIMS.CAN.AB.Electricity.Utility Generation.Base Load"

        class Model:
            graph = nx.DiGraph()
            graph.add_node(node, **{"2025": {PARAM.technologies: {"Natural Gas CC": {}, "Wind Onshore": {}}}})

            def get_param(self, parameter, _node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 1_000.0
                if parameter == PARAM.emissions_total_cumul_net:
                    return 200.0
                raise AssertionError(parameter)

        benchmarks = pd.DataFrame(
            [{"bench_node": node, "prov": "AB", "year": 2025, "benchmark_intensity": 0.0,
              "bench_unit": "tCO2e/MWh", "denom_unit_raw": "MWh", "benchmark_context": "CO2",
              "benchmark_sub_context": "Combustion", "market_active": True, "electricity_rate": 0.3552}]
        )
        account = model_year_accounts(Model(), 2025, benchmarks, {node: "MWh"}).iloc[0]
        # 1,000 MWh x 0.3552 = 355.2 permits against 200 t: 155.2 credits, wind included.
        self.assertAlmostEqual(account["allocated_permits"], 355.2)
        self.assertAlmostEqual(account["surplus_credits_generated"], 155.2)
        self.assertEqual(account["allocation_method"], "ELECTRICITY_UNIFORM_RATE_ALL_GENERATION")

    def test_electricity_fossil_rate_credits_only_fossil_generation(self):
        node = "CIMS.CAN.ON.Electricity.Utility Generation.Base Load"
        shares = {"Natural Gas CC": 0.4, "Wind Onshore": 0.6}

        class Model:
            graph = nx.DiGraph()
            graph.add_node(node, **{"2025": {PARAM.technologies: {tech: {} for tech in shares}}})

            def get_param(self, parameter, _node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 1_000.0
                if parameter == PARAM.emissions_total_cumul_net:
                    return 200.0
                if parameter == PARAM.market_share_total:
                    return shares[tech]
                raise AssertionError(parameter)

        benchmarks = pd.DataFrame(
            [{"bench_node": node, "prov": "ON", "year": 2025, "benchmark_intensity": 0.0,
              "bench_unit": "tCO2e/MWh", "denom_unit_raw": "MWh", "benchmark_context": "CO2",
              "benchmark_sub_context": "Combustion", "market_active": True, "electricity_rate": 0.31,
              "electricity_rate_scope": "fossil"}]
        )
        account = model_year_accounts(Model(), 2025, benchmarks, {node: "MWh"}).iloc[0]
        # Ontario EPS Method B: 400 gas MWh x 0.31 = 124 permits, wind gets none; 200 t owes 76.
        self.assertAlmostEqual(account["allocated_permits"], 124.0)
        self.assertAlmostEqual(account["credits_bought"], 76.0)
        self.assertEqual(account["allocation_method"], "ELECTRICITY_RATE_FOSSIL_GENERATION")

    def test_electricity_fuel_standards_replace_only_the_named_fuels(self):
        node = "CIMS.CAN.NS.Electricity.Utility Generation.Base Load"
        shares = {"Thermal Coal": 0.5, "Natural Gas CC": 0.2, "Wind Onshore": 0.3}

        class Model:
            graph = nx.DiGraph()
            graph.add_node(node, **{"2025": {PARAM.technologies: {tech: {} for tech in shares}}})

            def get_param(self, parameter, _node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 1_000.0
                if parameter == PARAM.emissions_total_cumul_net:
                    return 600.0
                if parameter == PARAM.market_share_total:
                    return shares[tech]
                raise AssertionError(parameter)

        benchmarks = pd.DataFrame(
            [{"bench_node": node, "prov": "NS", "year": 2025, "benchmark_intensity": 0.0,
              "bench_unit": "tCO2e/MWh", "denom_unit_raw": "MWh", "benchmark_context": "CO2",
              "benchmark_sub_context": "Combustion", "market_active": True, "electricity_rate": float("nan"),
              "electricity_rate_scope": "all", "electricity_fuel_rates": {"coal": 0.925}}]
        )
        account = model_year_accounts(Model(), 2025, benchmarks, {node: "MWh"}).iloc[0]
        # NS 2025: 500 coal MWh x 0.925 + 200 gas MWh x 0.37 (technology benchmark kept) = 536.5; wind none.
        self.assertAlmostEqual(account["allocated_permits"], 536.5)
        self.assertEqual(account["allocation_method"], "ELECTRICITY_FUEL_STANDARDS")

    def test_electricity_allocation_treats_rounding_noise_as_zero_share(self):
        from CIMS.obps_market import _electricity_allocated_permits

        node = "CIMS.CAN.SK.Electricity.Utility Generation.Base Load"

        class Model:
            def __init__(self, coal_share):
                self.coal_share = coal_share
                self.graph = nx.DiGraph()
                self.graph.add_node(
                    node, **{"2030": {PARAM.technologies: {"Thermal Coal": {}, "Natural Gas CC": {}}}}
                )

            def get_param(self, _parameter, _node, _year, tech=None):
                return {"Thermal Coal": self.coal_share, "Natural Gas CC": 1.0}[tech]

        self.assertAlmostEqual(
            _electricity_allocated_permits(Model(-7.076e-18), node, "2030", 100.0), 37.0
        )
        with self.assertRaisesRegex(ValueError, "Invalid market share"):
            _electricity_allocated_permits(Model(-0.01), node, "2030", 100.0)

    def test_facility_boundary_groups_nested_outputs_and_filters_external_sources(self):
        parent = "CIMS.CAN.AB.Sector.Parent"
        child = f"{parent}.Child"
        nested = f"{child}.Nested Account"
        nested_child = f"{nested}.Source"
        electricity = "CIMS.CAN.AB.Electricity"
        external_process = "CIMS.CAN.AB.Hydrogen"
        fuel = "CIMS.Generic Fuels.Natural Gas"

        class CoveredEmissions:
            emissions = {
                "Internal Technology": {
                    "CO2": {
                        "Combustion": {PARAM.year_value: 20.0},
                        "Fugitive": {PARAM.year_value: 100.0},
                    },
                    "CH4": {"Process": {PARAM.year_value: 3.0}},
                    "SF6": {"Process": {PARAM.year_value: 500.0}},
                },
                electricity: {
                    "CO2": {"Combustion": {PARAM.year_value: 100.0}}
                },
                external_process: {
                    "CO2": {"Process": {PARAM.year_value: 500.0}}
                },
                fuel: {"CO2": {"Combustion": {PARAM.year_value: 7.0}}},
                }

        class Model:
            graph = nx.DiGraph()
            graph.add_nodes_from(
                (node, {"2025": {PARAM.technologies: {}}})
                for node in (
                    parent,
                    child,
                    nested,
                    nested_child,
                    electricity,
                    external_process,
                    fuel,
                )
            )
            graph.add_edges_from(
                [
                    (parent, child, {PARAM.edge_type: ["structural"]}),
                    (child, nested, {PARAM.edge_type: ["structural"]}),
                    (nested, nested_child, {PARAM.edge_type: ["structural"]}),
                ]
            )

            @staticmethod
            def get_param(parameter, node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 100.0 if node in {parent, nested} else None
                if parameter == PARAM.emissions_total_cumul_net:
                    return CoveredEmissions()
                raise AssertionError((parameter, node, tech))

        benchmarks = pd.DataFrame(
            [
                {
                    "bench_node": node,
                    "prov": "AB",
                    "year": 2025,
                    "benchmark_intensity": 1.0 if node == parent else 2.0,
                    "bench_unit": "tCO2e/t",
                    "denom_unit_raw": "t",
                    "benchmark_context": "CO2",
                    "benchmark_sub_context": "Combustion",
                    "market_active": True,
                }
                for node in (parent, nested)
            ]
        )

        accounts = model_year_accounts(Model(), 2025, benchmarks, {parent: "t", nested: "t"})

        self.assertEqual(len(accounts), 1)
        account = accounts.iloc[0]
        self.assertEqual(account["bench_node"], parent)
        self.assertEqual(account["actual_emissions"], 30.0)
        self.assertEqual(account["allocated_permits"], 300.0)
        self.assertEqual(account["surplus_credits_generated"], 270.0)
        self.assertEqual(account["facility_benchmark_nodes"], 2)
        self.assertEqual(account["structural_boundary_nodes"], 4)
        self.assertEqual(account["included_emissions_source_keys"], 2)
        self.assertEqual(account["allocation_method"], "FACILITY_SUM_OF_NODE_ALLOCATIONS")

    def test_candidate_policy_caps_the_restored_checkpoint_technology(self):
        node = "CIMS.CAN.ON.Metal Smelting.HVAC.Space Heating"
        technology = "Space heat steam"

        class Model:
            graph = nx.DiGraph()
            graph.add_node(
                node,
                **{
                    "2045": {
                        PARAM.technologies: {
                            technology: {
                                PARAM.market_share_new_max: 1.0,
                                PARAM.retrofit_new_max: 1.0,
                            }
                        }
                    }
                },
            )

            def set_param(self, value, parameter, target, year, tech=None, save=False):
                self.graph.nodes[target][year][PARAM.technologies][tech][parameter] = value

            def get_param(self, parameter, target, year, tech=None):
                return self.graph.nodes[target][year][PARAM.technologies][tech][parameter]

        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "steam_cap.csv"
            pd.DataFrame(
                [
                    [node, technology, "market_share_new_max", 2045, 0],
                    [node, technology, "retrofit_new_max", 2045, 0],
                    [node, technology, "market_share_new_max", 2050, 0],
                ],
                columns=["Branch", "Technology", "Parameter", "Year", "Value"],
            ).to_csv(policy, index=False)
            model = Model()

            applied = apply_candidate_policy_files(model, 2045, [policy])

        self.assertEqual(applied, 2)
        self.assertEqual(
            model.get_param(PARAM.market_share_new_max, node, "2045", tech=technology),
            0,
        )
        self.assertEqual(
            model.get_param(PARAM.retrofit_new_max, node, "2045", tech=technology),
            0,
        )

    def test_candidate_policy_creates_a_cap_that_was_previously_defaulted(self):
        node = "CIMS.CAN.ON.Metal Smelting.HVAC.Space Heating"
        technology = "Space heat steam"

        class Model:
            graph = nx.DiGraph()
            graph.add_node(
                node,
                **{"2045": {PARAM.technologies: {technology: {}}}},
            )

            def create_param(
                self,
                value,
                parameter,
                target,
                year,
                tech=None,
                param_source=None,
            ):
                self.graph.nodes[target][year][PARAM.technologies][tech][parameter] = value
                return True

            def get_param(self, parameter, target, year, tech=None):
                return self.graph.nodes[target][year][PARAM.technologies][tech][parameter]

        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "steam_cap.csv"
            pd.DataFrame(
                [[node, technology, "market_share_new_max", 2045, 0]],
                columns=["Branch", "Technology", "Parameter", "Year", "Value"],
            ).to_csv(policy, index=False)
            model = Model()

            applied = apply_candidate_policy_files(model, 2045, [policy])

        self.assertEqual(applied, 1)
        self.assertEqual(
            model.get_param(PARAM.market_share_new_max, node, "2045", tech=technology),
            0,
        )

    def test_compliance_emissions_are_floored_at_zero(self):
        node = "CIMS.CAN.ON.Industry.Account"

        class Model:
            graph = nx.DiGraph()
            graph.add_node(node, **{"2025": {PARAM.technologies: {}}})

            @staticmethod
            def get_param(parameter, _node, _year, tech=None):
                if parameter == PARAM.provided_quantities:
                    return 100.0
                if parameter == PARAM.emissions_total_cumul_net:
                    return -10.0
                raise AssertionError((parameter, tech))

        benchmarks = pd.DataFrame(
            [
                {
                    "bench_node": node,
                    "prov": "ON",
                    "year": 2025,
                    "benchmark_intensity": 1.0,
                    "bench_unit": "tCO2e/t",
                    "denom_unit_raw": "t",
                    "benchmark_context": "CO2",
                    "benchmark_sub_context": "Process",
                    "market_active": True,
                }
            ]
        )

        account = model_year_accounts(Model(), 2025, benchmarks, {node: "t"}).iloc[0]

        self.assertEqual(account["actual_emissions_raw"], -10.0)
        self.assertEqual(account["actual_emissions"], 0.0)
        self.assertEqual(account["surplus_credits_generated"], 100.0)

    def test_tax_targets_can_exclude_mining_from_candidate_market(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pd.DataFrame(
                [
                    ["CIMS.CAN.AB.Mining", "AB", "tax", "CO2", "Combustion", "$", 2025, 95.0],
                    ["CIMS.CAN.AB.Electricity", "AB", "tax", "CO2", "Combustion", "$", 2025, 95.0],
                ],
                columns=[
                    "Branch", "Region", "Parameter", "Context", "Sub_Context",
                    "Unit", "Year", "Value",
                ],
            ).to_csv(root / "ref_obps_fed_ab.csv", index=False)

            targets = load_tax_targets(
                root, 2025, exclude_node_suffixes=(".Mining",)
            )

            self.assertEqual(targets["bench_node"].tolist(), ["CIMS.CAN.AB.Electricity"])

    def test_tax_path_rebased_at_two_percent_after_2025(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [[2020, 30.0], [2025, 68.341643], [2027, 81.1], [2030, 100.32135], [2035, 82.639007]]
            pd.DataFrame(
                [["CIMS.CAN.AB.Electricity", "AB", "tax", "CO2", "Combustion", "$/tCO2e", y, v] for y, v in rows],
                columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            ).to_csv(root / "ref_obps_fed_ab.csv", index=False)

            source = (root / "ref_obps_fed_ab.csv").read_bytes()

            # Source 2025 value kept, 2% after (first run of 11 Oct 2026).
            self.assertEqual(rebase_tax_path(root, index_2025=95 / 68.341643), 4)
            values = pd.read_csv(root / "ref_obps_fed_ab.csv").set_index("Year")["Value"]
            f2030 = 68.341643 / 95 / 1.02**5
            self.assertAlmostEqual(values[2020], 30.0)
            self.assertAlmostEqual(values[2025], 68.341643, places=5)
            self.assertAlmostEqual(values[2030], 170 * f2030, places=5)
            self.assertAlmostEqual(values[2035], 170 * f2030 / 1.02**5, places=5)
            self.assertAlmostEqual(values[2027], 0.6 * 68.341643 + 0.4 * 170 * f2030, places=5)

            # Default: 2020 dollars, CPI to 2025, then 2%.
            (root / "ref_obps_fed_ab.csv").write_bytes(source)
            rebase_tax_path(root)
            values = pd.read_csv(root / "ref_obps_fed_ab.csv").set_index("Year")["Value"]
            index_2025 = 164.2 / 137.0
            self.assertAlmostEqual(values[2020], 30.0)
            self.assertAlmostEqual(values[2025], 95 / index_2025, places=5)
            self.assertAlmostEqual(values[2035], 170 / index_2025 / 1.02**10, places=5)

    def test_tax_path_scales_a_provincial_path_by_the_same_factor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [[2020, 22.15], [2025, 28.66], [2030, 42.07], [2035, 82.639007], [2040, 67.758921], [2045, 55.579408], [2050, 45.789062]]
            pd.DataFrame(
                [["CIMS.CAN.QC", "QC", "tax", "CO2", "Combustion", "$/tCO2e", y, v] for y, v in rows],
                columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            ).to_csv(root / "ref_carbon_tax_qc.csv", index=False)

            rebase_tax_path(root, "ref_carbon_tax_*.csv")

            values = pd.read_csv(root / "ref_carbon_tax_qc.csv").set_index("Year")["Value"]
            index_2025 = 164.2 / 137.0
            self.assertAlmostEqual(values[2025], 28.66 * 95 / 68.341643 / index_2025, places=5)
            self.assertAlmostEqual(values[2030], 42.07 * 170 / 100.32135 / (index_2025 * 1.02**5), places=5)
            self.assertAlmostEqual(values[2035], 170 / (index_2025 * 1.02**10), places=5)

    def test_local_fuels_add_one_metallurgical_coal_factor(self):
        with tempfile.TemporaryDirectory() as directory:
            source, out = Path(directory, "src"), Path(directory, "out")
            source.mkdir()
            columns = ["Branch", "Type", "Region", "Service", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"]
            pd.DataFrame(
                [[MET_COAL_BRANCH, "Service", "CIMS", "Metallurgical Coal", "service_provide", "", "", "GJ", "", ""],
                 ["CIMS.Generic Fuels.Diesel", "Service", "CIMS", "Diesel", "emissions", "CO2", "Combustion", "tCO2/GJ", "", "0.0693"]],
                columns=columns,
            ).to_csv(source / "fuels_CIMS.csv", index=False)
            pd.DataFrame([], columns=columns).to_csv(source / "fuels_AB.csv", index=False)

            self.assertEqual(prepare_local_fuel_inputs(source, out), {"files": 2, "met_coal_rows_added": 1})

            fuels = pd.read_csv(out / "fuels_CIMS.csv", dtype=str, keep_default_na=False)
            factor = fuels[fuels["Branch"].eq(MET_COAL_BRANCH) & fuels["Parameter"].eq("emissions")]
            self.assertEqual(factor[["Context", "Unit", "Year", "Value"]].values.tolist(), [["CO2", "tCO2/GJ", "", "0.0946"]])
            self.assertEqual(fuels.index[fuels["Branch"].eq(MET_COAL_BRANCH)].tolist(), [0, 1])  # next to its fuel
            with self.assertRaisesRegex(ValueError, "already has"):
                prepare_local_fuel_inputs(out, Path(directory, "again"))

    def test_semantic_policy_blocks_by_default_and_can_exclude_provisionally(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = "CIMS.CAN.AB.Natural Gas.Production.Transmission"
            good = "CIMS.CAN.AB.Chemical Products.Chemical Product.Ammonia Methanol"
            pd.DataFrame(
                [
                    [bad, "AB", "benchmark", "CO2", "Combustion", "tCO2e/1000m3", 2025, 10.0],
                    [good, "AB", "benchmark", "CO2", "Combustion", "tCO2e/tonne", 2025, 1.0],
                ],
                columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            ).to_csv(root / "ref_obps_fed_ab.csv", index=False)
            pd.DataFrame(
                [
                    [bad, 2025, "quantity_provided", "1000m3", 100.0],
                    [bad, 2025, "emissions_total_cumul_net", "tCO2e", 50.0],
                    [good, 2025, "quantity_provided", "tonne", 100.0],
                    [good, 2025, "emissions_total_cumul_net", "tCO2e", 150.0],
                ],
                columns=["node", "year", "parameter", "unit", "value"],
            ).to_csv(root / "results.csv", index=False)

            with self.assertRaisesRegex(ValueError, "Semantic benchmark mappings block"):
                run_postprocess(root / "results.csv", root)

            outputs = run_postprocess(
                root / "results.csv",
                root,
                strict=True,
                semantic_mapping_policy="exclude",
            )
            accounts = outputs["credits_node_year"]
            self.assertEqual(accounts["bench_node"].tolist(), [good])
            self.assertEqual(accounts.iloc[0]["credits_bought"], 50.0)
            self.assertEqual(
                accounts.iloc[0]["accounting_scope"],
                "PROVISIONAL_MAPPING_FILTERED_SCOPE",
            )
            exclusions = outputs["semantic_mapping_exclusions"]
            self.assertEqual(exclusions["bench_node"].tolist(), [bad])
            self.assertEqual(
                exclusions.iloc[0]["provisional_treatment"],
                "EXCLUDED_FROM_SUPPLY_AND_DEMAND",
            )

    def test_long_format_accounting_and_inactive_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            benchmarks = pd.DataFrame(
                [
                    ["CIMS.CAN.AB.Sector.A", "AB", "benchmark", "CO2", "Combustion", "tCO2e/GWh", 2015, 0.0],
                    ["CIMS.CAN.AB.Sector.A", "AB", "benchmark", "CO2", "Combustion", "tCO2e/GWh", 2020, 100.0],
                    ["CIMS.CAN.AB.Sector.A", "AB", "benchmark", "CO2", "Combustion", "tCO2e/GWh", 2021, 100.0],
                    ["CIMS.CAN.AB.Sector.B", "AB", "benchmark", "CO2", "Combustion", "tCO2e/t", 2020, 1.5],
                ],
                columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            )
            benchmarks.to_csv(root / "ref_obps_fed_ab.csv", index=False)

            results = pd.DataFrame(
                [
                    ["CIMS.CAN.AB.Sector.A", 2015, "quantity_provided", "MWh", 2_000.0],
                    ["CIMS.CAN.AB.Sector.A", 2015, "emissions_total_cumul_net", "", 250.0],
                    ["CIMS.CAN.AB.Sector.A", 2020, "quantity_provided", "MWh", 2_000.0],
                    ["CIMS.CAN.AB.Sector.A", 2020, "emissions_total_cumul_net", "", 250.0],
                    ["CIMS.CAN.AB.Sector.B", 2020, "quantity_provided", "tonne", 100.0],
                    ["CIMS.CAN.AB.Sector.B", 2020, "emissions_total_cumul_net", "", 100.0],
                ],
                columns=["node", "year", "parameter", "unit", "value"],
            )
            results.to_csv(root / "results.csv", index=False)

            outputs = run_postprocess(
                root / "results.csv", root, market_start_year=2020, strict=True
            )
            accounts = outputs["credits_node_year"].set_index(["bench_node", "year"])
            historical = accounts.loc[("CIMS.CAN.AB.Sector.A", 2015)]
            self.assertFalse(historical["market_active"])
            self.assertEqual(historical["account_status"], "INACTIVE")
            self.assertTrue(pd.isna(historical["allocated_permits"]))

            account_a = accounts.loc[("CIMS.CAN.AB.Sector.A", 2020)]
            self.assertAlmostEqual(account_a["activity_conversion_factor"], 0.001)
            self.assertAlmostEqual(account_a["allocated_permits"], 200.0)
            self.assertAlmostEqual(account_a["credits_bought"], 50.0)

            account_b = accounts.loc[("CIMS.CAN.AB.Sector.B", 2020)]
            self.assertAlmostEqual(account_b["allocated_permits"], 150.0)
            self.assertAlmostEqual(account_b["surplus_credits_generated"], 50.0)
            self.assertAlmostEqual(account_b["credits_sold"], 50.0)

            market = outputs["market_summary"].set_index("year")
            self.assertFalse(market.loc[2015, "market_active"])
            self.assertTrue(pd.isna(market.loc[2015, "credits_bought"]))
            self.assertAlmostEqual(market.loc[2020, "credits_bought"], 50.0)
            self.assertAlmostEqual(market.loc[2020, "credits_sold"], 50.0)
            self.assertAlmostEqual(market.loc[2020, "imbalance_ratio"], 0.0)

            self.assertEqual(len(accounts.columns), len(set(accounts.columns)))
            self.assertNotIn(("CIMS.CAN.AB.Sector.A", 2021), accounts.index)

    def test_model_input_supplies_missing_result_unit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            node = "CIMS.CAN.AB.Sector.A"
            pd.DataFrame(
                [[node, "AB", "benchmark", "CO2", "Combustion", "tCO2e/GWh", 2020, 100.0]],
                columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
            ).to_csv(root / "ref_obps_fed_ab.csv", index=False)
            pd.DataFrame(
                [[node, "service_provide", "MWh"]],
                columns=["Branch", "Parameter", "Unit"],
            ).to_csv(root / "model.csv", index=False)
            pd.DataFrame(
                [
                    [node, 2020, "quantity_provided", "", 2_000.0],
                    [node, 2020, "emissions_total_cumul_net", "", 250.0],
                ],
                columns=["node", "year", "parameter", "unit", "value"],
            ).to_csv(root / "results.csv", index=False)

            outputs = run_postprocess(
                root / "results.csv",
                root,
                model_dir=root,
                market_start_year=2020,
                strict=True,
            )
            account = outputs["credits_node_year"].iloc[0]
            self.assertEqual(account["activity_unit_raw"], "MWh")
            self.assertAlmostEqual(account["allocated_permits"], 200.0)

    def test_local_input_preparation_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            path = source / "Ref_OBPS_Fed_AB.csv"
            frame = pd.DataFrame(
                [
                    ["CIMS.CAN.AB.Natural Gas Production", "AB", "benchmark", 2015, 0.0],
                    ["CIMS.CAN.AB.Natural Gas Production", "AB", "benchmark", 2020, 1.5],
                    ["CIMS.CAN.AB.Natural Gas Production", "AB", "tax", 2015, 30.0],
                    ["CIMS.CAN.AB.Natural Gas Production.Supply.Transmission", "AB", "benchmark", 2020, 2.0],
                    ["CIMS.CAN.AB.Mining.Final Product.Metal Open Pit", "AB", "benchmark", 2020, 0.6],
                ],
                columns=["Branch", "Region", "Parameter", "Year", "Value"],
            )
            frame.to_csv(path, index=False)

            report = prepare_local_obps_inputs(source, output)
            prepared = pd.read_csv(output / path.name)
            untouched = pd.read_csv(path)

            self.assertEqual(report["branches_fixed"], 4)
            self.assertEqual(report["benchmarks_blanked"], 1)
            self.assertEqual(report["mining_benchmark_rows_excluded"], 1)
            self.assertTrue(prepared.loc[0, "Branch"].endswith("Natural Gas.Production"))
            self.assertTrue(pd.isna(prepared.loc[0, "Value"]))
            self.assertEqual(prepared.loc[1, "Value"], 1.5)
            self.assertEqual(prepared.loc[2, "Value"], 30.0)
            self.assertTrue(
                prepared.loc[3, "Branch"].endswith("Natural Gas.Production.Transmission")
            )
            self.assertTrue(pd.isna(prepared.loc[4, "Value"]))
            self.assertTrue(untouched.loc[0, "Branch"].endswith("Natural Gas Production"))
            self.assertEqual(untouched.loc[0, "Value"], 0.0)
            self.assertIn("Coal Mining", SECTORS)
            self.assertIn("Petroleum Refining", SECTORS)

    def test_market_settings_make_foresight_explicitly_myopic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = prepare_local_market_settings(Path(directory) / "settings.csv")
            settings = pd.read_csv(path)
            self.assertEqual(set(settings["Context"]), set(SECTORS))
            self.assertEqual(set(settings["Value"]), {"Myopic"})

    def test_local_input_fixes_use_gdp_trajectory_and_exclude_bad_forestry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            node = "CIMS.CAN.AB.Light Industrial.Manufacturing.Wood Products"
            pd.DataFrame(
                [[node, "AB", "benchmark", "tCO2e/t", 2020, 0.5]],
                columns=["Branch", "Region", "Parameter", "Unit", "Year", "Value"],
            ).to_csv(source / "ref_obps_fed_ab.csv", index=False)
            trajectory = root / "trajectory.csv"
            pd.DataFrame(
                [["Wood Products", 2020, 89.0], ["Wood Products", 2050, 75.0]],
                columns=["service", "year", "benchmark_intensity"],
            ).to_csv(trajectory, index=False)

            prepare_local_obps_inputs(source, output, light_industrial_trajectory_path=trajectory)
            prepared = pd.read_csv(output / "ref_obps_fed_ab.csv").iloc[0]
            self.assertEqual(prepared["Unit"], "tCO2e/M$ GDP")
            self.assertEqual(prepared["Value"], 89.0)

            forestry_source = root / "forestry_source"
            forestry_output = root / "forestry_output"
            forestry_source.mkdir()
            (forestry_source / "forestry_AB.csv").write_text("Branch\nCIMS.CAN.AB.Forestry\n")
            (forestry_source / "forestry_NU.csv").write_text("Branch\nJCIMS.CAN.NU.Forestry\n")
            report = prepare_local_forestry_inputs(forestry_source, forestry_output)
            self.assertEqual(report, {"files": 1, "nunavut_file_excluded": 1})
            self.assertTrue((forestry_output / "forestry_AB.csv").exists())
            self.assertFalse((forestry_output / "forestry_NU.csv").exists())


if __name__ == "__main__":
    unittest.main()
