import numpy as np
import pandas as pd


def generate_13yr_index_data(years: int = 13, seed: int = 42) -> pd.DataFrame:
    '''Generate a realistic 13-year daily stock index time series (252 trading days/year).'''
    rng = np.random.default_rng(seed)
    n_days = years * 252
    dates = pd.bdate_range(end="2026-10-30", periods=n_days)

    dt = 1.0 / 252.0
    mu = 0.09
    sigma = 0.17
    shocks = rng.normal((mu - 0.5 * sigma ** 2) * dt, sigma * np.sqrt(dt), size=n_days)
    # Inject occasional market volatility shocks
    jump_idx = rng.choice(n_days, size=18, replace=False)
    shocks[jump_idx] += rng.normal(-0.02, 0.03, size=18)

    close = 5000.0 * np.exp(np.cumsum(shocks))
    df = pd.DataFrame({"Close": close}, index=dates)
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Volatility_10"] = df["Close"].pct_change().rolling(10).std()
    return df.dropna()


def load_csv_index(csv_path: str, date_col: str = "Date", close_col: str = "Close") -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=[date_col]).set_index(date_col).sort_index()
    out = pd.DataFrame({"Close": df[close_col].astype(float)})
    out["MA_5"] = out["Close"].rolling(5).mean()
    out["MA_20"] = out["Close"].rolling(20).mean()
    out["Volatility_10"] = out["Close"].pct_change().rolling(10).std()
    return out.dropna()


def create_univariate_sequences(series: np.ndarray, lookback: int = 60):
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback:i])
        y.append(series[i])
    X_arr = np.array(X, dtype=np.float32)[..., np.newaxis]
    y_arr = np.array(y, dtype=np.float32)
    return X_arr, y_arr


def create_lag_features(df: pd.DataFrame):
    feat = pd.DataFrame(index=df.index)
    feat["Lag_1"] = df["Close"].shift(1)
    feat["Lag_2"] = df["Close"].shift(2)
    feat["Lag_5"] = df["Close"].shift(5)
    feat["MA_5"] = df["MA_5"].shift(1)
    feat["MA_20"] = df["MA_20"].shift(1)
    feat["Vol_10"] = df["Volatility_10"].shift(1)
    feat["Target"] = df["Close"]
    return feat.dropna()
