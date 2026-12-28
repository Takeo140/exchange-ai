# FinExchange AI v1.0.0

An integrated AI platform prototype for financial exchanges (securities,
equities, futures, FX, crypto). Runs on `numpy` / `pandas` / `fastapi` /
`uvicorn` only, with no paid API keys or heavyweight ML libraries.

## Features

- **Multi-asset config**: tick size, lot, price limits, and fees for Japanese
  equities, index futures, US equities, FX, and crypto in one place
- **FIFO matching engine**: price-time priority (LIMIT / MARKET / IOC / FOK)
  with self-match prevention, L2 depth, spread, book imbalance, cancel rate
- **FIX 4.4 gateway**: lightweight NewOrderSingle / ExecutionReport codec
- **AI prediction and optimal execution**: pure-NumPy L2 logistic regression,
  regime detection, Almgren-Chriss-style TWAP scheduling and impact estimate
- **Market surveillance**: price-limit proximity, spoofing, wash trades,
  volume spikes, liquidity depletion, with regulatory references
- **Pre-trade risk controls**: fat-finger price bands, max notional, price
  limits, 95% VaR / ES, kill switch
- **Tamper-evident audit log**: SQLite with SHA-256 hash chain and full
  integrity verification API
- **Backtesting**: walk-forward evaluation with train/test separation
- **FastAPI and web dashboard**: book display, order entry, FIX messages,
  TWAP estimates, audit verification, AI assistant

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 main.py backtest --symbol 7203.T --bars 500
python3 main.py serve --host 127.0.0.1 --port 8000
```

## Notes

Research prototype and sandbox only; not investment advice. Connecting to a
real exchange, ATS/PTS, or broker requires the applicable certification,
system risk management, and compliance review.

## License

Apache-2.0.
