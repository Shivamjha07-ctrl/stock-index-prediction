import numpy as np
import pandas as pd

from .data_loader import create_lag_features


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mape = float(np.mean(np.abs(err / np.clip(np.abs(y_true), 1e-8, None))) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {"RMSE": rmse, "MAE": mae, "MAPE(%)": mape, "R2": r2}


class OLSRegressor:
    def __init__(self):
        self.coef_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xb = np.c_[np.ones(len(X)), X]
        self.coef_, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xb = np.c_[np.ones(len(X)), X]
        return Xb @ self.coef_


class RANSACLinearRegressor:
    '''Pure-NumPy RANSAC robust linear regressor for outlier-resilient forecasting.'''

    def __init__(self, n_iter: int = 200, sample_size: int = 12, residual_threshold: float | None = None, seed: int = 42):
        self.n_iter = n_iter
        self.sample_size = sample_size
        self.residual_threshold = residual_threshold
        self.seed = seed
        self.model_ = OLSRegressor()

    def fit(self, X: np.ndarray, y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        n = len(X)
        thresh = self.residual_threshold or float(np.median(np.abs(y - np.median(y))) * 0.5 + 1e-6)
        best_inliers = np.zeros(n, dtype=bool)

        for _ in range(self.n_iter):
            idx = rng.choice(n, size=min(self.sample_size, n), replace=False)
            cand = OLSRegressor().fit(X[idx], y[idx])
            residuals = np.abs(y - cand.predict(X))
            inliers = residuals <= thresh
            if inliers.sum() > best_inliers.sum():
                best_inliers = inliers

        if best_inliers.sum() >= X.shape[1] + 2:
            self.model_.fit(X[best_inliers], y[best_inliers])
        else:
            self.model_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict(X)


def benchmark_regressors(df: pd.DataFrame, test_ratio: float = 0.2) -> pd.DataFrame:
    feat = create_lag_features(df)
    split = int(len(feat) * (1.0 - test_ratio))
    train, test = feat.iloc[:split], feat.iloc[split:]

    y_tr, y_te = train["Target"].values, test["Target"].values
    X_uni_tr, X_uni_te = train[["Lag_1"]].values, test[["Lag_1"]].values
    cols_multi = ["Lag_1", "Lag_2", "Lag_5", "MA_5", "MA_20", "Vol_10"]
    X_mul_tr, X_mul_te = train[cols_multi].values, test[cols_multi].values

    models = [
        ("Linear Regression (Lag-1)", OLSRegressor(), X_uni_tr, X_uni_te),
        ("Multiple Regression (6 Features)", OLSRegressor(), X_mul_tr, X_mul_te),
        ("RANSAC Robust Regression", RANSACLinearRegressor(), X_mul_tr, X_mul_te),
    ]

    rows = []
    for name, mdl, xtr, xte in models:
        mdl.fit(xtr, y_tr)
        preds = mdl.predict(xte)
        m = regression_metrics(y_te, preds)
        rows.append({"Model": name, **m})
    return pd.DataFrame(rows)
