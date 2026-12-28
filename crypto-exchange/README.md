# CryptoExchange AI v1.0.0

An integrated AI system prototype for crypto exchanges: signal prediction,
market anomaly detection, compliance surveillance, risk management, paper
trading, REST API, and web dashboard. Runs on `numpy` / `pandas` / `fastapi` /
`uvicorn` only. Paper trading by default (`LIVE_TRADING_ENABLED=false`).

## Features

- **Market data and features**: regime-switching synthetic OHLCV and book
  imbalance, CSV loading, EMA/RSI/MACD/Bollinger/ATR/volume z-score
- **AI signal engine**: pure-NumPy L2 logistic regression with regime
  detection, ensemble judgment with explanations, JSON model weights
- **Anomaly and abuse detection**: flash crashes, volume spikes, spread
  blowouts, spoofing suspicion, wash trades
- **Risk management**: ATR-based sizing, exposure limits, daily loss limit,
  drawdown circuit breaker, kill switch
- **Execution**: paper-trading broker with fees and slippage; real-exchange
  adapter skeleton, locked by default
- **Backtesting**: walk-forward evaluation (return, max drawdown, Sharpe,
  Sortino, win rate, profit factor)
- **AI operations assistant**: balances, risk, signals, and alerts in chat
- **Persistence**: SQLite for orders, signals, anomalies, audit log
- **REST API and dashboard**: FastAPI with browser UI

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 main.py backtest --symbol BTC/USDT --bars 600
python3 main.py serve --host 127.0.0.1 --port 8000
```

## Notes

Research prototype and sandbox only; not investment advice. No real-market
validation is claimed.

## License

Apache-2.0.
