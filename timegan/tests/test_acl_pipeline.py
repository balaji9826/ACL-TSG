import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from acl_tsg.pipeline import ACLTSGConfig, run_acl_tsg
from acl_tsg.rules import OHLCV_FIELDS


class ACLTSGPipelineSmokeTests(unittest.TestCase):
    def test_tiny_cpu_run_saves_baseline_repair_and_matching_evaluations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "tiny_ohlcv.csv"
            output_dir = root / "run"

            steps = np.arange(80, dtype=np.float64)
            close = 90.0 + steps * 0.25
            frame = pd.DataFrame(
                {
                    "open": close + np.sin(steps / 3.0) * 0.2,
                    "high": close + 2.0,
                    "low": close - 2.0,
                    "close": close,
                    "volume": 1000.0 + steps * 3.0,
                }
            )
            frame.to_csv(source_path, index=False)

            config = ACLTSGConfig(
                csv_path=source_path,
                output_dir=output_dir,
                seed=123,
                sequence_length=4,
                train_ratio=0.6,
                validation_ratio=0.2,
                epochs=1,
                hidden_dim=4,
                num_layers=2,
                batch_size=5,
                torch_num_threads=1,
            )
            report = run_acl_tsg(config)

            expected_files = {
                "baseline_generated.csv",
                "repaired_generated.csv",
                "comparison_report.json",
                "configuration.json",
                "scaler_information.json",
            }
            self.assertEqual({path.name for path in output_dir.iterdir()}, expected_files)

            baseline_csv = pd.read_csv(output_dir / "baseline_generated.csv")
            repaired_csv = pd.read_csv(output_dir / "repaired_generated.csv")
            self.assertEqual(list(baseline_csv.columns[:2]), ["sequence_id", "time_step"])
            self.assertEqual(tuple(baseline_csv.columns[2:]), tuple(frame.columns))
            self.assertEqual(list(repaired_csv.columns), list(baseline_csv.columns))
            self.assertEqual(len(baseline_csv), report["generated_timepoints"])
            self.assertEqual(len(repaired_csv), report["generated_timepoints"])

            persisted = json.loads((output_dir / "comparison_report.json").read_text())
            saved_config = json.loads((output_dir / "configuration.json").read_text())
            scaler_info = json.loads((output_dir / "scaler_information.json").read_text())
            self.assertEqual(persisted["feature_order"], list(frame.columns))
            self.assertEqual(saved_config["seed"], 123)
            self.assertEqual(saved_config["feature_order"], list(frame.columns))
            self.assertEqual(scaler_info["feature_order"], list(frame.columns))
            self.assertEqual(scaler_info["fit_rows"], 48)
            self.assertEqual(
                persisted["rule_counts_repaired"]["total_rule_violations"], 0
            )
            self.assertEqual(
                persisted["repair_impact"]["changed_values"],
                sum(item["values_changed"] for item in persisted["features"].values()),
            )
            self.assertGreaterEqual(persisted["execution_time_seconds"], 0.0)
            self.assertEqual(len(OHLCV_FIELDS), 5)
            print(
                "Smoke actuals: "
                f"{persisted['generated_timepoints']} timepoints; violations "
                f"{persisted['rule_counts_baseline']['total_rule_violations']} -> "
                f"{persisted['rule_counts_repaired']['total_rule_violations']}; "
                f"changed {persisted['repair_impact']['changed_rows']} rows / "
                f"{persisted['repair_impact']['changed_values']} values."
            )

            repeated_dir = root / "repeat"
            run_acl_tsg(replace(config, output_dir=repeated_dir))
            self.assertEqual(
                (output_dir / "baseline_generated.csv").read_bytes(),
                (repeated_dir / "baseline_generated.csv").read_bytes(),
            )

            with self.assertRaises(FileExistsError):
                run_acl_tsg(config)

    def test_validation_selects_fixed_logic_weight_and_keeps_baseline_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_path = root / "tiny_validation_ohlcv.csv"
            output_dir = root / "selected_run"
            steps = np.arange(60, dtype=np.float64)
            close = 70.0 + steps * 0.15 + np.sin(steps / 4.0) * 0.3
            frame = pd.DataFrame(
                {
                    "open": close + np.sin(steps / 3.0) * 0.1,
                    "high": close + 0.7,
                    "low": close - 0.7,
                    "close": close,
                    "volume": 500.0 + steps * 2.0,
                }
            )
            frame.to_csv(source_path, index=False)

            config = ACLTSGConfig(
                csv_path=source_path,
                output_dir=output_dir,
                seed=202,
                sequence_length=4,
                train_ratio=0.6,
                validation_ratio=0.2,
                epochs=1,
                hidden_dim=3,
                num_layers=2,
                batch_size=5,
                torch_num_threads=1,
                logical_loss_weights=(0.0, 0.2),
            )
            report = run_acl_tsg(config)

            expected = {
                "baseline_generated.csv",
                "repaired_generated.csv",
                "acl_generated.csv",
                "acl_repaired.csv",
                "logical_loss_selection.json",
                "logical_loss_history.json",
                "configuration.json",
                "scaler_information.json",
                "comparison_report.json",
            }
            self.assertEqual({path.name for path in output_dir.iterdir()}, expected)
            selection = json.loads((output_dir / "logical_loss_selection.json").read_text())
            history = json.loads((output_dir / "logical_loss_history.json").read_text())
            self.assertEqual(selection["candidate_weights"], [0.0, 0.2])
            self.assertIn(selection["selected_weight"], [0.0, 0.2])
            self.assertFalse(selection["held_out_test_used_for_selection"])
            self.assertTrue(selection["price_anchors_sampled_from_training_close_only"])
            self.assertTrue(selection["candidates"][1]["validation"]["projection_applied"] is False)
            self.assertEqual(
                set(history["candidate_joint_history"]["weight_0.2"][0]["logical_components"]),
                {"order", "price_floor", "volume", "soft_rules", "total"},
            )
            self.assertTrue(report["logical_training"]["enabled"])
            self.assertFalse(report["logical_training"]["held_out_test_used_for_selection"])
            self.assertEqual(
                report["logical_training"]["selected_acl_rule_counts_repaired"]["total_rule_violations"],
                0,
            )


if __name__ == "__main__":
    unittest.main()
