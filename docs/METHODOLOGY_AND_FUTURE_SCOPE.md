# Forecasting Methodology & Industrial Future Scope

## Leakage Prevention & Validation Discipline
1. **Strict Chronological Split (80/20):** Zero random shuffling; all scalers (`MinMaxScaler` / standardization) are fit exclusively on the training horizon.
2. **Shift-Aligned Feature Engineering:** Every moving average, Bollinger Band, RSI, and volatility feature is shifted by at least 1 trading day before predicting $y_t$.
3. **Outlier Resilience:** Comparing OLS against **RANSAC** isolates the effect of tail-risk crash days on parameter estimation.

## Future Scope
- **Transformer & Patch-Based Forecasters:** Benchmark **PatchTST** and **Temporal Fusion Transformer (TFT)** for multi-horizon quantile prediction intervals (P10 / P50 / P90).
- **Multi-Modal Macro & News Sentiment Fusion:** Combine index OHLCV features with FinBERT news sentiment embeddings and macroeconomic yield-curve spreads.
- **MLOps & Low-Latency Serving:** Export trained sequence models to **ONNX Runtime** with MLflow experiment tracking and automated drift alerts.
