import os
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import CIMS
from CIMS.obps import load_activity_units, load_all_benchmarks
from CIMS.obps_baseline import apply_electricity_technology_benchmarks
from CIMS.obps_market import (
    _STATIC_MODEL_ATTRIBUTES,
    ReusableYearModel,
    evaluate_candidate,
    load_tax_targets,
)
from CIMS.obps_baseline import _compact_checkpoint_model
from CIMS.lcc_calculation import calc_price_subsidy
from CIMS.vintage_weighting import _get_vintage_weights


class VintageWeightingTest(unittest.TestCase):
    def test_small_positive_stock_keeps_its_actual_vintage(self):
        amount = 0.0002863815025639983

        class Model:
            base_year = 2000
            step = 5

            @staticmethod
            def get_param(parameter, node, year, tech=None, return_source=False,
                          dict_expected=False):
                values = {
                    "stock_total": amount,
                    "stock_new_remaining": {"2000": 0, "2005": amount, "2010": 0},
                    "stock_base_remaining": 0,
                    "stock_new": 0,
                    "stock_retrofit_added": 0,
                }
                value = values[parameter]
                return (value, "calculation") if return_source else value

        self.assertEqual(
            _get_vintage_weights(Model(), "node", "2015", "technology"),
            {"2000": 0.0, "2005": 1.0, "2010": 0.0, "2015": 0.0},
        )

    def test_inconsistent_numerical_residue_uses_current_vintage(self):
        class Model:
            base_year = 2000
            step = 5

            @staticmethod
            def get_param(parameter, node, year, tech=None, return_source=False,
                          dict_expected=False):
                values = {
                    "stock_total": 6e-12,
                    "stock_new_remaining": {"2000": 0, "2005": 2.4e-11, "2010": 0},
                    "stock_base_remaining": 0,
                    "stock_new": 0,
                    "stock_retrofit_added": 0,
                }
                value = values[parameter]
                return (value, "calculation") if return_source else value

        self.assertEqual(
            _get_vintage_weights(Model(), "node", "2015", "technology"),
            {"2015": 1},
        )


@unittest.skipUnless(
    os.environ.get("CIMS_RUN_INTEGRATION_TESTS") == "1",
    "set CIMS_RUN_INTEGRATION_TESTS=1 to run the model integration test",
)
class SegmentedRunIntegrationTest(unittest.TestCase):
    @staticmethod
    def build_model(year_list=None):
        model_path = "data/model_inputs/model"
        model = CIMS.Model(
            model_path=model_path,
            base_model="CIMS_base",
            region_list=["CIMS", "RoW", "CAN", "BC"],
            update_files={
                model_path: [
                    "fuels",
                    "transmission",
                    "electricity",
                    "DCC",
                    "DIC",
                    "FIC",
                    "market_share_limits",
                    "exogenous_prices",
                ]
            },
            year_list=year_list or [2000, 2005, 2010],
            sector_list=["Electricity"],
            default_values_csv_path="data/model_inputs/defaults/defaults_Parameters.csv",
            list_csv_path="data/model_inputs/defaults/defaults_Lists.csv",
        )
        model.validate_files()
        model.construct_graph()
        model.validate_graph()
        return model

    @staticmethod
    def run_model(model, **bounds):
        model.run(
            equilibrium_threshold=0.05,
            num_equilibrium_iterations=1,
            min_iterations=1,
            max_iterations=3,
            show_warnings=False,
            **bounds,
        )

    def test_segmented_pickle_resume_matches_continuous_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            continuous = self.build_model()
            self.run_model(continuous)
            self.assertEqual(set(continuous.convergence_by_year), {"2000", "2005", "2010"})
            self.assertTrue(
                all(result["converged"] for result in continuous.convergence_by_year.values())
            )

            segmented = self.build_model()
            self.run_model(segmented, stop_after=2005)
            self.assertEqual(segmented.status, "Run paused")
            self.assertEqual(segmented.last_solved_year, "2005")
            self.assertEqual([str(year) for year in segmented.years], ["2000", "2005", "2010"])
            with self.assertRaisesRegex(ValueError, "next unsolved year 2010"):
                self.run_model(segmented, start_year=2005)

            checkpoint = root / "checkpoint.pkl"
            segmented.save_model(str(checkpoint), save_changes=False)
            resumed = CIMS.load_model(checkpoint)
            self.run_model(resumed, start_year=2010)
            self.assertEqual(resumed.status, "Run completed")
            self.assertEqual(resumed.last_solved_year, "2010")
            self.assertEqual(set(resumed.convergence_by_year), {"2000", "2005", "2010"})
            with self.assertRaisesRegex(ValueError, "status 'Run completed'"):
                self.run_model(resumed)

            parameters = [
                "price",
                "quantity_provided",
                "stock_total",
                "emissions_total_cumul_net",
            ]
            expected = CIMS.log_model(
                continuous,
                root / "continuous.csv",
                parameter_list=parameters,
            )
            actual = CIMS.log_model(
                resumed,
                root / "segmented.csv",
                parameter_list=parameters,
            )

            self.assertEqual(list(expected.columns), list(actual.columns))
            self.assertEqual(len(expected), len(actual))
            for column in expected.columns[:-1]:
                pd.testing.assert_series_equal(
                    expected[column].fillna("<NA>").astype(str),
                    actual[column].fillna("<NA>").astype(str),
                    check_names=False,
                )
            expected_values = pd.to_numeric(expected["value"], errors="coerce")
            actual_values = pd.to_numeric(actual["value"], errors="coerce")
            self.assertTrue(
                np.allclose(expected_values, actual_values, rtol=1e-10, atol=1e-8, equal_nan=True)
            )

    def test_compact_checkpoint_resumes_with_identical_results(self):
        full = self.build_model()
        self.run_model(full, stop_after=2005)
        compact = pickle.loads(pickle.dumps(full))
        full_bytes = pickle.dumps(full, protocol=pickle.HIGHEST_PROTOCOL)
        _compact_checkpoint_model(compact)
        compact_bytes = pickle.dumps(compact, protocol=pickle.HIGHEST_PROTOCOL)
        self.assertLess(len(compact_bytes), len(full_bytes))

        full = pickle.loads(full_bytes)
        compact = pickle.loads(compact_bytes)
        self.run_model(full, start_year=2010)
        self.run_model(compact, start_year=2010)
        for node in full.graph:
            self.assertEqual(
                full.get_param("price", node, "2010"),
                compact.get_param("price", node, "2010"),
            )

    def _candidate_fixture(self, root):
        tax_node = "CIMS.CAN.BC.Electricity.Utility Generation"
        bench_node = f"{tax_node}.Base Load"
        model = self.build_model([2010, 2015, 2020])
        model.create_param(
            30.0, "tax", tax_node, "2020",
            context="CO2", sub_context="Combustion", param_source="test",
        )
        apply_electricity_technology_benchmarks(model)
        self.run_model(model, stop_after=2015)
        pd.DataFrame(
            [
                [tax_node, "BC", "tax", "CO2", "Combustion", "$/tCO2e", 2020, 30.0],
                [bench_node, "BC", "benchmark", "CO2", "Combustion", "tCO2e/MWh", 2020, 0.0],
            ],
            columns=["Branch", "Region", "Parameter", "Context", "Sub_Context", "Unit", "Year", "Value"],
        ).to_csv(root / "ref_obps_fed_bc.csv", index=False)
        benchmarks = load_all_benchmarks(root)
        inputs = (
            benchmarks,
            load_tax_targets(root, 2020),
            load_activity_units("data/model_inputs/model", benchmarks["bench_node"]),
        )
        return pickle.dumps(model), inputs

    def test_reused_year_model_matches_fresh_restore_exactly(self):
        options = {"num_equilibrium_iterations": 1, "min_iterations": 1, "max_iterations": 3}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, inputs = self._candidate_fixture(Path(directory))
            fresh = evaluate_candidate(checkpoint, 45.0, 2020, *inputs, run_kwargs=options)["model"]
            reusable = ReusableYearModel(checkpoint, 2020)
            evaluate_candidate(reusable, 123.0, 2020, *inputs, run_kwargs=options)
            reused = evaluate_candidate(reusable, 45.0, 2020, *inputs, run_kwargs=options)["model"]

        self.assertIs(reused, reusable.model)
        self.assertEqual(list(fresh.graph.nodes), list(reused.graph.nodes))
        for node, data in fresh.graph.nodes(data=True):
            for key, value in data.items():
                self.assertEqual(
                    pickle.dumps(value), pickle.dumps(reused.graph.nodes[node][key]), (node, key)
                )
        run_state = sorted(set(vars(fresh)) - _STATIC_MODEL_ATTRIBUTES)
        self.assertEqual(run_state, sorted(set(vars(reused)) - _STATIC_MODEL_ATTRIBUTES))
        for key in run_state:
            expected, actual = getattr(fresh, key), getattr(reused, key)
            if isinstance(expected, pd.DataFrame):
                pd.testing.assert_frame_equal(expected, actual)
            else:
                self.assertEqual(expected, actual, key)

    def test_market_price_map_matches_scalar_price_and_rebate_can_be_removed(self):
        options = {"num_equilibrium_iterations": 1, "min_iterations": 1, "max_iterations": 3}
        bench_node = "CIMS.CAN.BC.Electricity.Utility Generation.Base Load"
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, (benchmarks, targets, units) = self._candidate_fixture(Path(directory))
            scalar = evaluate_candidate(
                checkpoint, 45.0, 2020, benchmarks, targets, units, run_kwargs=options
            )
            mapped = evaluate_candidate(
                checkpoint,
                {"BC": 45.0},
                2020,
                benchmarks.assign(market_id="BC"),
                targets.assign(market_id="BC"),
                units,
                run_kwargs=options,
            )
            no_rebate = evaluate_candidate(
                checkpoint, 45.0, 2020, benchmarks, targets, units,
                run_kwargs=options, zero_lcc_benchmarks=True,
            )

        pd.testing.assert_frame_equal(
            scalar["accounts"], mapped["accounts"].drop(columns="market_id")
        )
        self.assertEqual(list(mapped["market_id_summary"]["market_id"]), ["BC"])
        self.assertEqual(list(scalar["sector_summary"]["sector"]), ["Electricity"])
        self.assertGreater(no_rebate["zeroed_lcc_benchmarks"], 0)
        self.assertGreater(calc_price_subsidy(scalar["model"], bench_node, "2020", "Thermal Coal"), 0)
        self.assertEqual(calc_price_subsidy(no_rebate["model"], bench_node, "2020", "Thermal Coal"), 0)
        self.assertEqual(
            no_rebate["model"].get_param(
                "tax", bench_node, "2020", context="CO2", sub_context="Combustion"
            ),
            45.0,
        )

    def test_fixed_generation_mix_sets_total_shares_only_in_listed_years(self):
        from CIMS.obps_baseline import apply_fixed_generation_mix

        node = "CIMS.CAN.BC.Electricity.Utility Generation.Base Load"
        free = self.build_model([2000, 2005, 2010])
        self.run_model(free)
        fixed = self.build_model([2000, 2005, 2010])
        techs = list(fixed.graph.nodes[node]["2005"]["technologies"])
        chosen = [tech for tech in ("Hydro Reservoir", "Natural Gas CC") if tech in techs]
        self.assertEqual(len(chosen), 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mix.csv"
            path.write_text(
                "# test\nnode,year,tech,share\n"
                f"{node},2005,{chosen[0]},0.75\n{node},2005,{chosen[1]},0.25\n",
                encoding="utf-8",
            )
            self.assertEqual(apply_fixed_generation_mix(fixed, path), 1)
        self.run_model(fixed)

        def shares(model, year):
            return {
                tech: model.get_param("market_share_total", node, year, tech=tech) for tech in techs
            }

        self.assertAlmostEqual(shares(fixed, "2005")[chosen[0]], 0.75)
        self.assertAlmostEqual(shares(fixed, "2005")[chosen[1]], 0.25)
        self.assertAlmostEqual(sum(shares(fixed, "2005").values()), 1.0)
        self.assertNotAlmostEqual(shares(free, "2005")[chosen[0]], 0.75, places=3)
        # Years without a fixed mix keep the model's own shares.
        self.assertEqual(shares(free, "2010"), shares(fixed, "2010"))
        self.assertEqual(shares(free, "2000"), shares(fixed, "2000"))

    def test_candidate_trials_restore_independent_checkpoint_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tax_node = "CIMS.CAN.BC.Electricity.Utility Generation"
            bench_node = f"{tax_node}.Base Load"
            model = self.build_model([2010, 2015, 2020])
            model.create_param(
                30.0,
                "tax",
                tax_node,
                "2020",
                context="CO2",
                sub_context="Combustion",
                param_source="test",
            )
            applied = apply_electricity_technology_benchmarks(model)
            self.assertGreater(applied, 0)
            self.run_model(model, stop_after=2015)
            checkpoint = pickle.dumps(model)

            pd.DataFrame(
                [
                    [tax_node, "BC", "tax", "CO2", "Combustion", "$/tCO2e", 2020, 30.0],
                    [bench_node, "BC", "benchmark", "CO2", "Combustion", "tCO2e/MWh", 2020, 0.0],
                ],
                columns=[
                    "Branch",
                    "Region",
                    "Parameter",
                    "Context",
                    "Sub_Context",
                    "Unit",
                    "Year",
                    "Value",
                ],
            ).to_csv(root / "ref_obps_fed_bc.csv", index=False)
            benchmarks = load_all_benchmarks(root)
            tax_targets = load_tax_targets(root, 2020)
            activity_units = load_activity_units(
                "data/model_inputs/model", benchmarks["bench_node"]
            )
            options = {
                "num_equilibrium_iterations": 1,
                "min_iterations": 1,
                "max_iterations": 3,
            }

            high = evaluate_candidate(
                checkpoint,
                123.0,
                2020,
                benchmarks,
                tax_targets,
                activity_units,
                run_kwargs=options,
            )
            low = evaluate_candidate(
                checkpoint,
                45.0,
                2020,
                benchmarks,
                tax_targets,
                activity_units,
                run_kwargs=options,
            )

            high_tax = high["model"].get_param(
                "tax", tax_node, "2020", context="CO2", sub_context="Combustion"
            )
            low_tax = low["model"].get_param(
                "tax", tax_node, "2020", context="CO2", sub_context="Combustion"
            )
            inherited_tax, inherited_source = high["model"].get_param(
                "tax",
                bench_node,
                "2020",
                context="CO2",
                sub_context="Combustion",
                return_source=True,
            )
            self.assertEqual(high_tax, 123.0)
            self.assertEqual(low_tax, 45.0)
            self.assertEqual(inherited_tax, 123.0)
            self.assertEqual(inherited_source, "inheritance")
            self.assertAlmostEqual(
                calc_price_subsidy(
                    high["model"], bench_node, "2020", "Thermal Coal"
                ),
                0.51 * 123.0,
            )
            self.assertEqual(
                calc_price_subsidy(
                    high["model"], bench_node, "2020", "Hydro Reservoir"
                ),
                0.0,
            )
            self.assertTrue(high["account_problems"].empty)
            self.assertEqual(high["accounts"].iloc[0]["account_status"], "OK")
            self.assertEqual(
                high["accounts"].iloc[0]["allocation_method"],
                "ELECTRICITY_TECHNOLOGY_OUTPUT_SHARE",
            )

    def test_required_convergence_does_not_advance_checkpoint_state(self):
        model = self.build_model([2010, 2015])
        self.run_model(model, stop_after=2010)

        with self.assertRaisesRegex(RuntimeError, "did not converge for year 2015"):
            model.run(
                equilibrium_threshold=0.05,
                num_equilibrium_iterations=2,
                min_iterations=1,
                max_iterations=1,
                show_warnings=False,
                start_year=2015,
                stop_after=2015,
                raise_on_nonconvergence=True,
            )

        self.assertEqual(model.last_solved_year, "2010")
        self.assertFalse(model.convergence_by_year["2015"]["converged"])

    def test_market_share_relaxation_is_validated(self):
        model = self.build_model([2010, 2015])
        with self.assertRaisesRegex(ValueError, "market_share_relaxation"):
            model.run(market_share_relaxation=0)
        with self.assertRaisesRegex(ValueError, "price_relaxation"):
            model.run(price_relaxation=0)

    def test_price_relaxation_is_recorded_without_changing_the_threshold(self):
        model = self.build_model([2010, 2015])
        self.run_model(model, price_relaxation=0.5)
        self.assertEqual(model.price_relaxation, 0.5)
        self.assertEqual(model.convergence_by_year["2015"]["price_relaxation"], 0.5)
        self.assertEqual(
            model.convergence_by_year["2015"]["equilibrium_threshold"], 0.05
        )

if __name__ == "__main__":
    unittest.main()
