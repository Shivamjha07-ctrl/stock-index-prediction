import unittest
import numpy as np

from src.data_loader import generate_13yr_index_data, create_univariate_sequences
from src.regression_models import benchmark_regressors


class TestStockIndexPipeline(unittest.TestCase):
    def test_13yr_data_and_regressors(self):
        df = generate_13yr_index_data(years=13, seed=7)
        self.assertGreater(len(df), 3200)

        X, y = create_univariate_sequences(df["Close"].values, lookback=60)
        self.assertEqual(X.shape[1:], (60, 1))
        self.assertEqual(len(X), len(y))

        res = benchmark_regressors(df)
        self.assertEqual(len(res), 3)
        self.assertTrue((res["R2"] > 0.95).all())


if __name__ == "__main__":
    unittest.main()
