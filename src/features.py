import numpy as np
import pandas as pd


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    '''Compute leak-free technical indicators for 13-year stock index forecasting.'''
    out = df.copy()
    close = out["Close"]

    out["Log_Return"] = np.log(close / close.shift(1))
    out["EMA_12"] = close.ewm(span=12, adjust=False).mean()
    out["EMA_26"] = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = out["EMA_12"] - out["EMA_26"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI_14"] = 100.0 - (100.0 / (1.0 + rs))

    ma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    out["BB_Upper"] = ma20 + 2.0 * std20
    out["BB_Lower"] = ma20 - 2.0 * std20
    return out.dropna()
