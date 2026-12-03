import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .backtester import strategy_backtest
from .data_loader import create_lag_features, generate_13yr_index_data, load_csv_index
from .features import add_technical_indicators
from .regression_models import OLSRegressor, RANSACLinearRegressor, benchmark_regressors


def main():
    parser = argparse.ArgumentParser(description="Run 13-year Stock Index Prediction benchmark & plots.")
    parser.add_argument("--csv", default=None, help="Optional CSV path with Date,Close columns")
    parser.add_argument("--years", type=int, default=13, help="Years of synthetic index data if --csv omitted")
    parser.add_argument("--save-dir", default=None, help="Directory to save publication-grade plots")
    args = parser.parse_args()

    df = load_csv_index(args.csv) if args.csv else generate_13yr_index_data(years=args.years)
    enriched = add_technical_indicators(df)
    print(f"Dataset span: {df.index.min().date()} -> {df.index.max().date()} ({len(df)} trading days)")

    results = benchmark_regressors(df)
    print("\n=== Classical & Robust Regression Benchmark (13-Year Out-of-Sample Test) ===")
    print(results.to_string(index=False))

    feat = create_lag_features(df)
    split = int(len(feat) * 0.8)
    train, test = feat.iloc[:split], feat.iloc[split:]
    cols = ["Lag_1", "Lag_2", "Lag_5", "MA_5", "MA_20", "Vol_10"]
    ransac = RANSACLinearRegressor().fit(train[cols].values, train["Target"].values)
    preds = ransac.predict(test[cols].values)
    bt = strategy_backtest(test["Lag_1"].values, test["Target"].values, preds)
    print("\n=== Walk-Forward Signal Backtest (RANSAC, 5 bps cost) ===")
    for k, v in bt.items():
        print(f"  {k}: {v:.2f}")

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        # Plot 1: 13-year trajectory + Bollinger Bands
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(enriched.index, enriched["Close"], label="Index Close", color="#1E3A8A", linewidth=1.2)
        ax.fill_between(enriched.index, enriched["BB_Lower"], enriched["BB_Upper"], color="#93C5FD", alpha=0.35, label="20-Day Bollinger Band (±2σ)")
        ax.axvline(test.index[0], color="#DC2626", linestyle="--", linewidth=1.1, label="Train/Test Split (80/20)")
        ax.set_title("13-Year Stock Index Trajectory & Volatility Regimes")
        ax.set_ylabel("Index Level")
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.save_dir, "index_13yr_regime_analysis.png"), dpi=160)
        plt.close(fig)

        # Plot 2: Out-of-sample forecast vs actual & residuals
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
        ax1.plot(test.index, test["Target"], label="Actual Index", color="#0F172A", linewidth=1.4)
        ax1.plot(test.index, preds, label="RANSAC Forecast", color="#05966E", linestyle="--", linewidth=1.2)
        ax1.set_title("Out-of-Sample Forecast & Residual Diagnostics (Final 20% Horizon)")
        ax1.set_ylabel("Index Level")
        ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.3)
        residuals = test["Target"].values - preds
        ax2.bar(test.index, residuals, color="#6366F1", alpha=0.6, width=2.0)
        ax2.axhline(0, color="#111827", linewidth=0.8)
        ax2.set_ylabel("Residual")
        ax2.grid(True, linestyle="--", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.save_dir, "forecast_and_residuals.png"), dpi=160)
        plt.close(fig)
        print(f"Saved charts -> {args.save_dir}")


if __name__ == "__main__":
    main()
