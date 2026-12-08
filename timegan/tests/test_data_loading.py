import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data_loading import load_dataset
from utils import chronological_preprocessing


class DatasetLoadingTests(unittest.TestCase):
    def test_two_arbitrary_csv_paths_load_their_own_numeric_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_path = root / "north_sensor.csv"
            second_path = root / "south_sensor.csv"
            first_values = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
            second_values = np.array([[101.0, 7.0], [202.0, 8.0]])
            pd.DataFrame(first_values, columns=["temperature", "pressure"]).to_csv(
                first_path, index=False
            )
            pd.DataFrame(second_values, columns=["voltage", "current"]).to_csv(
                second_path, index=False
            )

            loaded_first = load_dataset(first_path)
            loaded_second = load_dataset(second_path)

        np.testing.assert_array_equal(loaded_first, first_values)
        np.testing.assert_array_equal(loaded_second, second_values)
        self.assertNotEqual(loaded_first.shape, (10000, 5))
        self.assertFalse(np.array_equal(loaded_first, loaded_second))

    def test_missing_csv_path_raises_instead_of_returning_fallback_data(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_path = Path(directory) / "does_not_exist.csv"
            with self.assertRaises(FileNotFoundError):
                load_dataset(missing_path)

    def test_stock_loader_keeps_baseline_adjusted_close_drop(self):
        stock_path = Path(__file__).resolve().parents[1] / "data" / "stock_data.csv"

        loaded = load_dataset(stock_path)

        self.assertEqual(loaded.shape, (3685, 5))
        self.assertTrue(np.isfinite(loaded).all())

    def test_chronological_preprocessing_keeps_train_only_scaler(self):
        data = np.column_stack((np.arange(10), np.arange(10) * 2)).astype(float)

        train, validation, test, scaler = chronological_preprocessing(
            data,
            sequence_length=2,
            train_ratio=0.6,
            val_ratio=0.2,
            random_state=0,
        )

        np.testing.assert_array_equal(scaler.data_max_, [5.0, 10.0])
        np.testing.assert_array_equal(scaler.data_min_, [0.0, 0.0])
        self.assertGreater(float(validation.max()), 1.0)
        self.assertGreater(float(test.max()), 1.0)
        self.assertEqual(train.shape[1:], (2, 2))


if __name__ == "__main__":
    unittest.main()
