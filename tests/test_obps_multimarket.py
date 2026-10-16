import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import pandas as pd

from CIMS.obps_allocation_effect import compare_accounts
from CIMS.obps_market import (
    apply_coverage_share,
    apply_plant_spread,
    clear_market,
    sector_summary,
    zero_graph_benchmarks,
)
from CIMS.obps_multimarket import (
    apply_benchmark_overrides,
    apply_coverage_shares,
    apply_electricity_rates,
    apply_plant_groups,
    assign_markets,
    clear_markets,
    load_market_map,
    bank_offered,
    load_initial_bank,
    load_market_prices,
    load_market_rules,
    load_offset_supply,
    offsets_at,
)
from CIMS.utils.parameter import list as PARAM


def targets(*markets):
    return pd.DataFrame({"market_id": list(markets)})


def benchmarks(*markets, year=2030):
    return pd.DataFrame({"market_id": list(markets), "year": year, "market_active": True})


def joint_result(prices, imbalances, year=2030, converged=True):
    """A fake CIMS candidate: every market trades 100 credits plus its signed imbalance."""
    rows = [
        {
            "market_id": market,
            "year": year,
            "market_active": True,
            "accounts_complete": True,
            "credits_bought": 100.0 + max(imbalances[market], 0.0),
            "surplus_credits_generated": 100.0 + max(-imbalances[market], 0.0),
        }
        for market in prices
    ]
    summary = pd.DataFrame(rows)
    return {
        "model": dict(prices),
        "market_price": dict(prices),
        "accounts": summary,
        "market_summary": summary,
        "province_summary": summary,
        "sector_summary": summary,
        "market_id_summary": summary,
        "model_converged": converged,
    }


class MarketMapTest(unittest.TestCase):
    def write_map(self, text):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "markets.csv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_most_specific_rule_wins_and_linked_provinces_share_a_market(self):
        market_map = load_market_map(
            self.write_map(
                "# comment\nprov,sector,market_id\n"
                "ab,*,WEST\nBC,*,WEST\nAB,Electricity,AB_POWER\n*,Electricity,POWER\n*,*,REST\n"
            )
        )
        frame = pd.DataFrame(
            {
                "prov": ["AB", "AB", "BC", "ON", "ON"],
                "bench_node": [
                    "CIMS.CAN.AB.Electricity.Utility Generation.Base Load",
                    "CIMS.CAN.AB.Petroleum Crude.Production",
                    "CIMS.CAN.BC.Electricity.Utility Generation.Base Load",
                    "CIMS.CAN.ON.Electricity.Utility Generation.Base Load",
                    "CIMS.CAN.ON.Iron and Steel",
                ],
            }
        )
        self.assertEqual(
            list(assign_markets(frame, market_map)["market_id"]),
            ["AB_POWER", "WEST", "WEST", "POWER", "REST"],
        )

    def test_unmapped_accounts_and_duplicate_rules_are_rejected(self):
        market_map = load_market_map(self.write_map("prov,sector,market_id\nAB,*,AB\n"))
        frame = pd.DataFrame({"prov": ["BC"], "bench_node": ["CIMS.CAN.BC.Hydrogen"]})
        with self.assertRaisesRegex(ValueError, "No market is defined for BC"):
            assign_markets(frame, market_map)
        with self.assertRaisesRegex(ValueError, "twice"):
            load_market_map(self.write_map("prov,sector,market_id\nAB,*,A\nab,*,B\n"))

    def test_benchmark_overrides_scale_only_the_named_nodes_and_years(self):
        frame = pd.DataFrame(
            {
                "bench_node": ["CIMS.CAN.SK.Mining.Potash.Solution Mining"] * 2 + ["CIMS.CAN.ON.Lime"],
                "year": [2025, 2030, 2025],
                "benchmark_intensity": [1.0, 1.0, 1.0],
            }
        )
        path = self.write_map(
            "# note\nbench_node_suffix,year,scale\n"
            "Potash.Solution Mining,,2\nSolution Mining,2030,3\n"
        )
        self.assertEqual(
            list(apply_benchmark_overrides(frame, path)["benchmark_intensity"]), [2.0, 6.0, 1.0]
        )
        self.assertEqual(list(frame["benchmark_intensity"]), [1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "matches nothing"):
            apply_benchmark_overrides(
                frame, self.write_map("bench_node_suffix,year,scale\nCement,,0\n")
            )

    def test_coverage_shares_scale_emissions_and_permits_together(self):
        benchmarks = pd.DataFrame(
            {
                "bench_node": ["CIMS.CAN.AB.Petroleum Crude.Production.Light Medium", "CIMS.CAN.SK.Petroleum Crude.Production.Light Medium", "CIMS.CAN.AB.Hydrogen.Production"],
                "prov": ["AB", "SK", "AB"],
            }
        )
        path = self.write_map(
            "prov,bench_node_part,coverage_share\n*,Petroleum Crude,0.2\nSK,Light Medium,0.5\n"
        )
        shares = apply_coverage_shares(benchmarks, path)
        self.assertEqual(list(shares["coverage_share"]), [0.2, 0.5, 1.0])
        accounts = pd.DataFrame(
            {
                "account_status": ["OK", "OK"],
                "coverage_share": [0.25, 1.0],
                "actual_emissions": [100.0, 40.0],
                "allocated_permits": [60.0, 50.0],
            }
        )
        scaled = apply_coverage_share(accounts)
        self.assertEqual(list(scaled["actual_emissions"]), [25.0, 40.0])
        self.assertEqual(list(scaled["credits_bought"]), [10.0, 0.0])
        self.assertEqual(list(scaled["surplus_credits_generated"]), [0.0, 10.0])
        with self.assertRaisesRegex(ValueError, "matches nothing"):
            apply_coverage_shares(
                benchmarks, self.write_map("prov,bench_node_part,coverage_share\nON,Cement,0.5\n")
            )

    def test_electricity_rate_scope_and_ontario_eps_factors(self):
        node = "CIMS.CAN.{}.Electricity.Utility Generation.Base Load"
        benchmarks = pd.DataFrame({"bench_node": [node.format("AB"), node.format("ON")], "prov": ["AB", "ON"], "year": [2025, 2025]})
        rates = apply_electricity_rates(benchmarks, self.write_map("prov,year,rate,scope\nAB,2025,0.3552,\nON,2025,0.31,fossil\n"))
        self.assertEqual(list(rates["electricity_rate_scope"]), ["all", "fossil"])
        with self.assertRaisesRegex(ValueError, "all, fossil, coal, oil or gas"):
            apply_electricity_rates(benchmarks, self.write_map("prov,year,rate,scope\nON,2025,0.31,steam\n"))
        fuels = apply_electricity_rates(benchmarks, self.write_map("prov,year,rate,scope\nON,2025,0.7,coal\nON,2025,0.39,gas\n"))
        self.assertEqual(fuels["electricity_fuel_rates"].iloc[1], {"coal": 0.7, "gas": 0.39})
        with self.assertRaisesRegex(ValueError, "mix one rate and fuel standards"):
            apply_electricity_rates(benchmarks, self.write_map("prov,year,rate,scope\nON,2025,0.7,coal\nON,2025,0.31,fossil\n"))

        import importlib.util
        spec = importlib.util.spec_from_file_location("build_inputs", Path(__file__).parents[1] / "tools" / "build_obps_calibration_inputs.py")
        tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tool)
        account = lambda part, process: type("A", (), {"bench_node": f"CIMS.CAN.ON.{part}", "process_emissions": process, "actual_emissions": 1.0})
        # Tables 4.1/4.2 of the Ontario TAEL methodology: 2030 factors 0.871 (process) and 0.791 (other).
        self.assertAlmostEqual(tool.on_fraction(2030, account("Chemical Products.X", 1.0)), 0.871)
        self.assertAlmostEqual(tool.on_fraction(2035, account("Chemical Products.X", 0.0)), 0.791)
        self.assertAlmostEqual(tool.on_fraction(2023, account("Natural Gas.Production.Transmission", 0.0)), 0.776)
        self.assertAlmostEqual(tool.on_fraction(2020, account("Industrial Minerals.X", 0.5)), 0.96)
        # Canada-Alberta agreement: 0.80 in 2026, -1.5 points to 2030, -1.0 to 2040; oil sands -2.0 throughout.
        alberta = lambda part: type("A", (), {"bench_node": f"CIMS.CAN.AB.{part}"})
        self.assertAlmostEqual(tool.tier_fraction_agreement(2030, alberta("Chemical Products.X")), 0.74)
        self.assertAlmostEqual(tool.tier_fraction_agreement(2045, alberta("Chemical Products.X")), 0.64)
        self.assertAlmostEqual(tool.tier_fraction_agreement(2040, alberta("Petroleum Crude.Bitumen.Mining")), 0.52)
        # Provincial rules (variant "provincial"): SK Table 1, NB Schedule A, NS Schedule A, BC RF formula.
        acct = lambda sector, process=0.0, node="X": type("A", (), {"sector": sector, "bench_node": f"CIMS.CAN.P.{sector}.{node}",
                                                                    "process_emissions": process, "actual_emissions": 1.0})
        self.assertAlmostEqual(tool.sk_fraction(2030, acct("Mining")), 0.85)
        self.assertAlmostEqual(tool.sk_fraction(2045, acct("Natural Gas")), 0.80)
        self.assertAlmostEqual(tool.nb_fraction(2025, acct("Pulp and Paper")), 0.92)
        self.assertAlmostEqual(tool.nb_fraction(2050, acct("Pulp and Paper")), 0.82)
        self.assertAlmostEqual(tool.ns_fraction(2030, acct("Industrial Minerals")), 0.92)
        self.assertAlmostEqual(tool.ns_fraction(2030, acct("Natural Gas")), 0.88)
        self.assertAlmostEqual(tool.bc_fraction(2030, acct("Coal Mining")), 0.59)
        self.assertAlmostEqual(tool.bc_fraction(2030, acct("Industrial Minerals", process=1.0)), 0.90)
        self.assertAlmostEqual(tool.bc_fraction(2020, acct("Metal Smelting", node="Primary Metals.Aluminum.Electrolysis")), 0.95)

    def test_plant_groups_split_gross_positions_but_keep_the_net(self):
        benchmarks = pd.DataFrame({"bench_node": ["CIMS.CAN.ON.Chemical Products.X", "CIMS.CAN.AB.Chemical Products.X"], "prov": ["ON", "AB"]})
        groups = apply_plant_groups(benchmarks, self.write_map("prov,bench_node_part,spread\nON,Chemical Products,0.2\n"))
        self.assertEqual(list(groups["plant_spread"]), [0.2, 0.0])
        accounts = pd.DataFrame({"account_status": ["OK", "OK"], "plant_spread": [0.2, 0.0],
                                 "actual_emissions": [100.0, 100.0], "allocated_permits": [90.0, 90.0]})
        split = apply_plant_spread(accounts)
        # Halves at 80 and 120 t against 45 permits each: the clean half earns 5, the other owes 15.
        self.assertEqual(list(split["credits_bought"]), [15.0, 10.0])
        self.assertEqual(list(split["surplus_credits_generated"]), [5.0, 0.0])
        with self.assertRaisesRegex(ValueError, "matches nothing"):
            apply_plant_groups(benchmarks, self.write_map("prov,bench_node_part,spread\nON,Cement,0.2\n"))

    def test_initial_bank_loads_usable_vintages_for_known_markets(self):
        bank, _ = load_initial_bank(self.write_map("market_id,vintage,credits\nAB_TIER,2025,40\nAB_TIER,2025,7\nON_EPS,2024,1\n"),
                                 {"AB_TIER", "ON_EPS"}, 2025, "fifo-5yr")
        self.assertEqual(bank, {"AB_TIER": {2025: 47.0}, "ON_EPS": {2024: 1.0}})
        with self.assertRaisesRegex(ValueError, "not in the map"):
            load_initial_bank(self.write_map("market_id,vintage,credits\nXX,2025,1\n"), {"AB_TIER"}, 2025, "fifo-5yr")
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            load_initial_bank(self.write_map("market_id,vintage,credits\nAB_TIER,2019,1\n"), {"AB_TIER"}, 2025, "fifo-5yr")
        # A resumed run (first_year None) reads the file without the vintage check.
        self.assertEqual(load_initial_bank(self.write_map("market_id,vintage,credits\nAB_TIER,2019,1\n"), {"AB_TIER"}, None, "fifo-5yr")[0], {"AB_TIER": {2019: 1.0}})

    def test_bank_min_price_and_market_prices(self):
        banks, min_prices = load_initial_bank(self.write_map("market_id,vintage,credits,min_price\nAB_TIER,2025,40,20\n"),
                                              {"AB_TIER"}, 2025, "fifo-5yr")
        self.assertEqual(min_prices, {"AB_TIER": 20.0})
        # Holders' minimum prices spread from 20 to the fund price 70: none below 20, half at 45, all at 70.
        self.assertEqual([bank_offered(40.0, p, 20.0, 70.0) for p in (10.0, 45.0, 70.0)], [0.0, 20.0, 40.0])
        self.assertEqual(bank_offered(40.0, 10.0, None, 70.0), 40.0)
        from CIMS.obps_market import settle_bank
        ledger = settle_bank({2025: 40.0}, 2025, "fifo-5yr", 30.0, 0.0, next_year=2030, bank_release=20.0)
        self.assertEqual((ledger["bank_surrendered"], ledger["residual_excess_demand"]), (20.0, 10.0))
        self.assertEqual(ledger["bank_after"], {2025: 20.0})
        prices = load_market_prices(self.write_map("market_id,year,credit_use_limit,fund_price,price_floor\nAB_TIER,2030,0.9,67.86,35.41\nFED_OBPS,2030,0.75,,\n"))
        self.assertEqual(prices, {2030: {"AB_TIER": (67.86, 35.41)}})

    def test_offset_supply_loads_by_year_and_market(self):
        supply = load_offset_supply(
            self.write_map(
                "# note\nmarket_id,year,offsets\nAB,2025,7000000\nAB,2030,7000000\nBC,2025,500000\n"
            )
        )
        self.assertEqual(
            supply,
            {2025: {"AB": [(0.0, 7000000.0)], "BC": [(0.0, 500000.0)]}, 2030: {"AB": [(0.0, 7000000.0)]}},
        )
        curve = load_offset_supply(
            self.write_map("market_id,year,offsets,price\nAB,2025,7,25\nAB,2025,5,60\n")
        )[2025]["AB"]
        for price, expected in ((0, 0), (10, 2.8), (25, 7), (42.5, 9.5), (60, 12), (95, 12)):
            self.assertAlmostEqual(offsets_at(curve, price), expected)
        self.assertEqual(offsets_at([(0.0, 5.0)], 0.0), 5.0)

    def test_market_rules_and_benchmark_values_by_province(self):
        rules = load_market_rules(
            self.write_map("market_id,year,credit_use_limit\nAB,2025,0.8\nFED,2025,0.75\n")
        )
        self.assertEqual(rules, {2025: {"AB": 0.8, "FED": 0.75}})
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            load_market_rules(self.write_map("market_id,year,credit_use_limit\nAB,2025,1.2\n"))
        frame = pd.DataFrame(
            {
                "bench_node": ["CIMS.CAN.AB.Lime", "CIMS.CAN.ON.Lime", "CIMS.CAN.ON.Lime"],
                "prov": ["AB", "ON", "ON"],
                "year": [2025, 2025, 2030],
                "benchmark_intensity": [1.0, 1.0, 1.0],
            }
        )
        path = self.write_map(
            "prov,bench_node_suffix,year,scale,value\n*,Lime,,2,\nAB,Lime,2025,,0.5\n"
        )
        self.assertEqual(
            list(apply_benchmark_overrides(frame, path)["benchmark_intensity"]), [0.5, 2.0, 2.0]
        )

    def test_shipped_market_maps_load(self):
        for path in Path("data/obps_markets").glob("*.csv"):
            self.assertFalse(load_market_map(path).empty, path)


class ClearMarketsTest(unittest.TestCase):
    def solve(self, response, markets, **options):
        prices = []

        def candidate(_checkpoint, price, *_args, **_kwargs):
            prices.append(dict(price))
            return joint_result(price, response(price))

        settings = {
            "price_ceiling": 100,
            "imbalance_tolerance": 0.001,
            "seed_prices": {market: 40.0 for market in markets},
            **options,
        }
        with patch("CIMS.obps_market.evaluate_candidate", side_effect=candidate):
            result = clear_markets(
                b"checkpoint", 2030, benchmarks(*markets), targets(*markets), {}, **settings
            )
        return result, prices

    def test_one_market_reproduces_the_national_price_sequence(self):
        national_prices = []

        def national(_checkpoint, price, *_args, **_kwargs):
            national_prices.append(price)
            summary = joint_result({"CAN": price}, {"CAN": 23.0 - 0.7 * price})
            summary["market_summary"] = summary["market_summary"].assign(
                credits_sold=lambda frame: frame["surplus_credits_generated"]
            )
            return summary

        with patch("CIMS.obps_market.evaluate_candidate", side_effect=national):
            expected = clear_market(
                b"checkpoint",
                2030,
                pd.DataFrame(),
                pd.DataFrame(),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.001,
                seed_price=40,
            )
        result, prices = self.solve(lambda p: {"CAN": 23.0 - 0.7 * p["CAN"]}, ["CAN"])

        self.assertEqual(expected["status"], "CLEARED")
        self.assertEqual(result["status"], "CLEARED")
        self.assertEqual([price["CAN"] for price in prices], national_prices)
        self.assertEqual(result["market_prices"]["CAN"], expected["market_price"])

    def test_two_coupled_markets_clear_at_different_prices(self):
        # Each market's demand falls with its own price and rises a little with the other's.
        def response(p):
            return {
                "AB": 60.0 - 1.0 * p["AB"] + 0.1 * p["ROC"],
                "ROC": 10.0 - 1.0 * p["ROC"] + 0.1 * p["AB"],
            }

        result, prices = self.solve(response, ["AB", "ROC"])

        self.assertEqual(result["status"], "CLEARED")
        self.assertGreater(result["market_prices"]["AB"], result["market_prices"]["ROC"])
        for market, imbalance in response(result["market_prices"]).items():
            self.assertLess(abs(imbalance), 0.11, market)
        self.assertLess(len(prices), 20)
        self.assertTrue(result["trials"].query("trial == trial.max()")["accepted"].all())

    def test_backstop_floor_and_bank_settle_each_market_separately(self):
        def response(p):
            return {"AB": 500.0 - p["AB"], "QC": -50.0 - p["QC"], "SK": 30.0 - p["SK"]}

        result, _ = self.solve(
            response,
            ["AB", "QC", "SK"],
            allow_backstop=True,
            accept_floor_surplus=True,
            bank_available={"SK": 10.0},
        )

        self.assertEqual(result["status"], "CLEARED")
        self.assertEqual(result["market_prices"]["AB"], 100)
        self.assertEqual(result["market_prices"]["QC"], 0)
        self.assertAlmostEqual(result["market_prices"]["SK"], 20.0, delta=0.2)
        self.assertEqual(
            result["market_statuses"],
            {"AB": "CLEARED_WITH_BACKSTOP", "QC": "CLEARED_AT_FLOOR", "SK": "CLEARED"},
        )
        final = result["trials"].query("trial == trial.max()").set_index("market_id")
        self.assertEqual(final.loc["AB", "backstop_volume"], 400.0)
        self.assertEqual(final.loc["AB", "backstop_payment"], 40000.0)

    def test_offsets_add_to_supply_and_shrink_the_backstop(self):
        response = lambda p: {"AB": 500.0 - p["AB"], "BC": 30.0 - p["BC"]}
        without, _ = self.solve(response, ["AB", "BC"], allow_backstop=True)
        with_offsets, _ = self.solve(
            response, ["AB", "BC"], allow_backstop=True, offset_supply={"AB": 150.0, "BC": 5.0}
        )
        final = with_offsets["trials"].query("trial == trial.max()").set_index("market_id")
        self.assertEqual(final.loc["AB", "backstop_volume"], 250.0)
        self.assertEqual(without["trials"].query("trial == trial.max()").set_index("market_id").loc["AB", "backstop_volume"], 400.0)
        self.assertEqual(final.loc["AB", "offsets_available"], 150.0)
        self.assertAlmostEqual(with_offsets["market_prices"]["BC"], 25.0, delta=0.2)

    def test_offset_curve_and_credit_use_limit(self):
        # AB owes 400 above what it generates; offsets come in at $50 or more.
        response = lambda p: {"AB": 400.0, "BC": 30.0 - p["BC"]}
        result, _ = self.solve(
            response,
            ["AB", "BC"],
            allow_backstop=True,
            offset_supply={"AB": [(50.0, 100.0)]},
            credit_use_limit={"AB": 0.8},
        )
        final = result["trials"].query("trial == trial.max()").set_index("market_id")
        # Bought 500, generated 100: 20% of 500 (100) goes to the fund first; the remaining
        # 400 needed meets 100 generated + 100 offsets at the $100 ceiling; 200 more backstop.
        self.assertAlmostEqual(final.loc["AB", "fund_minimum"], 100.0)
        self.assertEqual(final.loc["AB", "offsets_available"], 100.0)
        self.assertAlmostEqual(final.loc["AB", "backstop_volume"], 300.0)
        self.assertEqual(final.loc["BC", "fund_minimum"], 0.0)

    def test_kinked_supply_bisects_instead_of_creeping(self):
        # Offsets make supply flat above $60 and steep below: plain interpolation creeps.
        def response(p):
            offsets = 12.0 if p["AB"] >= 60 else 7.0 + 5.0 * max(p["AB"] - 25.0, 0.0) / 35.0 if p["AB"] >= 25 else 7.0 * p["AB"] / 25.0
            return {"AB": 11.7 - offsets}

        result, prices = self.solve(response, ["AB"], seed_prices={"AB": 68.0})
        self.assertEqual(result["status"], "CLEARED")
        self.assertAlmostEqual(result["market_prices"]["AB"], 57.9, delta=0.5)
        self.assertLessEqual(len(prices), 8)
        self.assertIn("BISECTION", set(result["trials"]["stage"]))

    def test_without_a_backstop_the_blocking_market_is_named(self):
        result, _ = self.solve(
            lambda p: {"AB": 500.0 - p["AB"], "ROC": 20.0 - p["ROC"]}, ["AB", "ROC"]
        )
        self.assertFalse(result["cleared"])
        self.assertEqual(result["status"], "CEILING_BINDING")
        self.assertEqual(result["blocking_market"], "AB")

    def test_search_pauses_and_resumes_from_saved_trials(self):
        response = lambda p: {"AB": 60.0 - p["AB"], "ROC": 10.0 - p["ROC"]}
        full, full_prices = self.solve(response, ["AB", "ROC"])
        paused, _ = self.solve(response, ["AB", "ROC"], max_new_trials=2)
        self.assertEqual(paused["status"], "PAUSED_BETWEEN_CANDIDATES")
        self.assertEqual(paused["next_prices"], full_prices[2])

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trials.csv"
            paused["trials"].to_csv(path, index=False)
            saved = pd.read_csv(path).fillna({"market_status": ""})
        resumed, _ = self.solve(response, ["AB", "ROC"], initial_trials=saved)
        self.assertEqual(resumed["market_prices"], full["market_prices"])
        self.assertEqual(len(resumed["trials"]), len(full["trials"]))

    def test_markets_need_both_tax_targets_and_accounts(self):
        with self.assertRaisesRegex(ValueError, r"\['MINING'\]"):
            clear_markets(
                b"checkpoint",
                2030,
                benchmarks("CAN", "MINING"),
                targets("CAN"),
                {},
                price_ceiling=100,
                imbalance_tolerance=0.01,
                seed_prices={"CAN": 40.0},
            )


class RollingRunTest(unittest.TestCase):
    def test_rerun_reuses_accepted_years_and_carries_the_bank(self):
        import json
        import CIMS.obps_multimarket as mm

        class Solved:
            def save_model(self, path, save_changes=False):
                Path(path).write_bytes(b"solved")

        built_from, solved_years = [], []

        class RecordingYearModel:
            def __init__(self, checkpoint, year):
                built_from.append((year, checkpoint))

        def cleared(year_model, year, *_args, bank_available=None, **_kwargs):
            solved_years.append((year, dict(bank_available)))
            summary = pd.DataFrame([{"market_id": "CAN", "year": year, "credits_bought": 100.0,
                                     "surplus_credits_generated": 110.0}])
            return {"status": "CLEARED", "cleared": True, "blocking_market": None,
                    "market_prices": {"CAN": 40.0}, "market_statuses": {"CAN": "CLEARED"},
                    "next_prices": None, "trials": pd.DataFrame([{"trial": 1}]), "model": Solved(),
                    "accounts": summary, "market_summary": summary, "market_id_summary": summary,
                    "province_summary": summary, "sector_summary": summary}

        node = "CIMS.CAN.AB.Cement.X"
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            mm,
            audit_local_obps_inputs=lambda: (None, pd.DataFrame()),
            market_benchmarks=lambda *_: pd.DataFrame({"bench_node": [node], "prov": ["AB"]}),
            load_activity_units=lambda *_: {},
            load_tax_targets=lambda *_a, **_k: pd.DataFrame({"bench_node": [node], "prov": ["AB"], "base_tax": [55.0]}),
            ReusableYearModel=RecordingYearModel,
            clear_markets=cleared,
            _compact_checkpoint_model=lambda model: model,
        ):
            markets = Path(directory) / "map.csv"
            markets.write_text("prov,sector,market_id\n*,*,CAN\n", encoding="utf-8")
            start = Path(directory) / "checkpoint_2020.pkl"
            start.write_bytes(b"base-2020")
            out = Path(directory) / "out"
            mm.run_rolling_markets(start, markets, out, years=[2025])
            # The same command over more years: 2025 is reused, 2030 starts from 2025's checkpoint.
            mm.run_rolling_markets(start, markets, out, years=[2025, 2030])
            status_2030 = json.loads((out / "2030" / "status.json").read_text(encoding="utf-8"))

        self.assertEqual([year for year, _ in solved_years], [2025, 2030])
        self.assertEqual(built_from, [(2025, b"base-2020"), (2030, b"solved")])
        # 2025's 10 unused credits are offered in 2030.
        self.assertEqual(solved_years[1][1], {"CAN": 10.0})
        self.assertEqual(status_2030["market_ledgers"]["CAN"]["bank_surrendered"], 10.0)

    def test_seed_run_prices_and_no_final_checkpoint(self):
        import json
        import CIMS.obps_multimarket as mm

        class Solved:
            def save_model(self, path, save_changes=False):
                Path(path).write_bytes(b"solved")

        seeds_used = []

        def cleared(year_model, year, *_args, seed_prices=None, **_kwargs):
            seeds_used.append((year, dict(seed_prices)))
            summary = pd.DataFrame([{"market_id": "CAN", "year": year, "credits_bought": 100.0,
                                     "surplus_credits_generated": 100.0}])
            return {"status": "CLEARED", "cleared": True, "blocking_market": None,
                    "market_prices": {"CAN": 40.0}, "market_statuses": {"CAN": "CLEARED"},
                    "next_prices": None, "trials": pd.DataFrame([{"trial": 1}]), "model": Solved(),
                    "accounts": summary, "market_summary": summary, "market_id_summary": summary,
                    "province_summary": summary, "sector_summary": summary}

        node = "CIMS.CAN.AB.Cement.X"
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            mm,
            audit_local_obps_inputs=lambda: (None, pd.DataFrame()),
            market_benchmarks=lambda *_: pd.DataFrame({"bench_node": [node], "prov": ["AB"]}),
            load_activity_units=lambda *_: {},
            load_tax_targets=lambda *_a, **_k: pd.DataFrame({"bench_node": [node], "prov": ["AB"], "base_tax": [55.0]}),
            ReusableYearModel=lambda checkpoint, year: None,
            clear_markets=cleared,
            _compact_checkpoint_model=lambda model: model,
        ):
            markets = Path(directory) / "map.csv"
            markets.write_text("prov,sector,market_id\n*,*,CAN\n", encoding="utf-8")
            start = Path(directory) / "checkpoint_2040.pkl"
            start.write_bytes(b"base")
            reference = Path(directory) / "reference"
            (reference / "2050").mkdir(parents=True)
            (reference / "2050" / "status.json").write_text(
                json.dumps({"cleared": True, "market_prices": {"CAN": 33.0}}), encoding="utf-8")
            out = Path(directory) / "out"
            mm.run_rolling_markets(start, markets, out, years=[2045, 2050], seed_run=reference)
            status_2050 = json.loads((out / "2050" / "status.json").read_text(encoding="utf-8"))
            mm.run_rolling_markets(start, markets, out, years=[2045, 2050])  # all reused
            saved = sorted(path.name for path in out.glob("checkpoint_*.pkl"))

        # 2045 has no reference year, so it starts at the ceiling; 2050 starts at the reference price.
        self.assertEqual(seeds_used, [(2045, {"CAN": 55.0}), (2050, {"CAN": 33.0})])
        self.assertEqual(status_2050["seed_run"], str(reference))
        self.assertNotIn("checkpoint", status_2050)
        self.assertEqual(len(saved), 1)  # 2045 only; the rerun solved nothing again


class AllocationEffectTest(unittest.TestCase):
    def test_zeroing_benchmarks_touches_only_the_requested_year(self):
        def value(number):
            return {"CO2": {"Combustion": {PARAM.year_value: number, PARAM.param_source: "model"}}}

        graph = nx.DiGraph()
        graph.add_node(
            "cement",
            **{
                "2025": {PARAM.benchmark: value(0.7)},
                "2030": {
                    PARAM.benchmark: value(0.6),
                    PARAM.technologies: {"Gas": {PARAM.benchmark: value(0.37)}, "Wind": {}},
                },
            },
        )
        graph.add_node("other", **{"2025": {}, "2030": {PARAM.benchmark: value(None)}})
        model = type("Model", (), {"graph": graph})()

        self.assertEqual(zero_graph_benchmarks(model, 2030), 2)
        node = graph.nodes["cement"]
        self.assertEqual(node["2030"][PARAM.benchmark]["CO2"]["Combustion"][PARAM.year_value], 0.0)
        gas = node["2030"][PARAM.technologies]["Gas"][PARAM.benchmark]
        self.assertEqual(gas["CO2"]["Combustion"][PARAM.year_value], 0.0)
        self.assertEqual(node["2025"][PARAM.benchmark]["CO2"]["Combustion"][PARAM.year_value], 0.7)

    def test_comparison_and_sector_summary(self):
        def accounts(emissions):
            return pd.DataFrame(
                {
                    "bench_node": ["CIMS.CAN.AB.Petroleum Crude.Production", "CIMS.CAN.QC.Pulp and Paper.Paper"],
                    "prov": ["AB", "QC"],
                    "year": 2030,
                    "market_active": True,
                    "account_status": "OK",
                    "activity": [10.0, 5.0],
                    "actual_emissions": emissions,
                    "allocated_permits": [8.0, 6.0],
                    "credits_bought": [max(emissions[0] - 8.0, 0.0), 0.0],
                    "surplus_credits_generated": [0.0, max(6.0 - emissions[1], 0.0)],
                    "credits_sold": [0.0, max(6.0 - emissions[1], 0.0)],
                }
            )

        effect = compare_accounts(accounts([12.0, 4.0]), accounts([11.0, 4.0]))
        self.assertEqual(list(effect["sector"]), ["Petroleum Crude", "Pulp and Paper"])
        self.assertEqual(list(effect["actual_emissions_rebate_effect"]), [1.0, 0.0])

        by_sector = sector_summary(accounts([12.0, 4.0])).set_index("sector")
        self.assertEqual(by_sector.loc["Petroleum Crude", "credits_bought"], 4.0)
        self.assertEqual(by_sector.loc["Pulp and Paper", "credits_sold"], 2.0)


if __name__ == "__main__":
    unittest.main()
