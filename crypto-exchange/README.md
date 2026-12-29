# CryptoExchange AI v2.0.0 (Enterprise Edition)

An integrated AI system prototype for crypto exchanges: signal prediction,
market anomaly detection, compliance surveillance, risk management, paper
trading, REST API, and web dashboard. Runs on `numpy` / `pandas` / `fastapi` /
`uvicorn` only. Paper trading by default (`LIVE_TRADING_ENABLED=false`).

## v2.0 highlights

- **Three-model ensemble AI**: pure-NumPy L2 logistic regression, one-hidden-
  layer MLP, and Gaussian naive Bayes, with JSON weights and feature
  attribution (SHAP-style approximation) for explained judgments
- **Crypto-specific anomaly detection**: flash crashes, volume spikes, book
  imbalance, wash trades, plus funding-rate anomalies and cross-exchange
  price divergence (arbitrage/oracle anomalies)
- **Advanced risk management**: VaR (95%/99%) and CVaR (expected shortfall),
  confidence-scaled sizing with correlation penalty, daily loss limit,
  drawdown kill switch
- **Walk-forward and Monte Carlo validation**: periodic-retraining backtest,
  buy-and-hold comparison (alpha), bootstrap Monte Carlo stress test
  (5/50/95 percentiles)
- **FastAPI v2.0 and dashboard**: explanation, risk-metrics, and backtest
  endpoints with stress results

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 main.py backtest --symbol BTC/USDT --bars 600
python3 main.py serve --host 127.0.0.1 --port 8000
```

## Notes

Research prototype and sandbox only; not investment advice. No real-market
validation is claimed. Live exchange connection is locked by default.

## License

Apache-2.0.
