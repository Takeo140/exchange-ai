# FinExchange AI v2.0.0 (Institutional Edition)

An integrated AI platform prototype for financial exchanges (securities,
equities, futures, FX, crypto). Runs on `numpy` / `pandas` / `fastapi` /
`uvicorn` only, with no paid API keys or heavyweight ML libraries.

## v2.0 highlights

- **Ensemble AI with explanations**: pure-NumPy L2 logistic regression plus a
  one-hidden-layer MLP, with feature attribution (SHAP-style approximation)
- **Optimal execution**: TWAP and U-shaped VWAP scheduling, Almgren-Chriss-style
  temporary and permanent market-impact estimates
- **FIFO book, call auction, mass cancel**: LIMIT / MARKET / IOC / FOK,
  self-match prevention, call-auction equilibrium price, `mass_cancel_client`
- **FIX 4.4**: NewOrderSingle, ExecutionReport, OrderCancelRequest, Tag 10
  checksum verification
- **Surveillance v2.0**: price limits, spoofing, wash trades, plus momentum
  ignition and mark-the-close detection
- **Stress-scenario risk review**: fat-finger checks and 95% VaR/ES in the
  spirit of SEC 15c3-5 / MiFID II, plus a shock-scenario stress-test API
- **Tamper-evident audit log**: SQLite with SHA-256 hash chain and full
  integrity verification API
- **FastAPI v2.0**: auction, VWAP, FIX cancel, stress-test, and explanation
  endpoints, with a web dashboard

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
