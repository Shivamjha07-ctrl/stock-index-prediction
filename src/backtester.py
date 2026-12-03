import numpy as np


def directional_accuracy(y_prev: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    actual_dir = np.sign(y_true - y_prev)
    pred_dir = np.sign(y_pred - y_prev)
    return float(np.mean(actual_dir == pred_dir) * 100.0)


def strategy_backtest(y_prev: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, tx_cost_bps: float = 5.0) -> dict:
    '''Long/Flat signal backtest with transaction costs vs. Buy-and-Hold benchmark.'''
    returns = (y_true - y_prev) / np.clip(y_prev, 1e-8, None)
    signal = (y_pred > y_prev).astype(float)
    turnover = np.abs(np.diff(np.r_[0.0, signal]))
    strat_ret = signal * returns - turnover * (tx_cost_bps / 10000.0)

    cum_strat = float(np.prod(1.0 + strat_ret) - 1.0) * 100.0
    cum_bh = float(np.prod(1.0 + returns) - 1.0) * 100.0
    sharpe = float(np.mean(strat_ret) / max(np.std(strat_ret), 1e-9) * np.sqrt(252))
    return {
        "Strategy_Return(%)": cum_strat,
        "BuyHold_Return(%)": cum_bh,
        "Annualized_Sharpe": sharpe,
        "Directional_Acc(%)": directional_accuracy(y_prev, y_true, y_pred),
    }
