# Stock Index Prediction — 13-Year Deep Learning & Robust Regression Benchmark

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A leak-free, end-to-end **13-year stock index forecasting and backtesting framework** comparing deep sequence architectures (**LSTM, Bidirectional LSTM, 1D-CNN, Simple RNN, GRU**) against statistical & robust regressors (**Linear Regression, Multiple Regression, RANSAC**), authored by **Shivam Kumar Jha** (`Shivamjha07-ctrl`).

## 13-Year Trajectory & Out-of-Sample Diagnostics
![13-Year Stock Index Regime Analysis](docs/assets/index_13yr_regime_analysis.png)
![Forecast and Residual Diagnostics](docs/assets/forecast_and_residuals.png)

## Key Engineering Highlights
- **Leak-Free Feature Pipeline (`src/features.py`):** Shift-aligned RSI-14, MACD, EMA-12/26, 20-day Bollinger Bands, and rolling volatility.
- **Deep Sequence Suite (`src/deep_models.py`):** Modular TensorFlow/Keras builders for LSTM, Bi-LSTM, Causal 1D-CNN, Simple RNN, and GRU.
- **Transaction-Cost-Aware Backtester (`src/backtester.py`):** Evaluates directional accuracy, annualized Sharpe ratio, and strategy return vs. Buy-and-Hold.

## Quick Start
```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 -m src.evaluate --years 13 --save-dir docs/assets
```

See [`docs/METHODOLOGY_AND_FUTURE_SCOPE.md`](docs/METHODOLOGY_AND_FUTURE_SCOPE.md) for validation discipline and the PatchTST / FinBERT / ONNX serving roadmap.

## Author
**Shivam Kumar Jha** — B.Tech. ECE, Birla Institute of Technology, Mesra  
GitHub: [@Shivamjha07-ctrl](https://github.com/Shivamjha07-ctrl) | Email: `jhas5984@gmail.com`
