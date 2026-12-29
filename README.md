# Exchange AI

Two exchange-system AI prototypes by Takeo Yamamoto, released under Apache-2.0.

- [`fin-exchange/`](fin-exchange/) — FinExchange AI v2.0: a multi-asset
  exchange platform prototype (equities, futures, FX, crypto) with a FIFO
  matching engine and call auction, FIX 4.4 gateway, market surveillance,
  pre-trade risk controls with stress testing, hash-chained audit log,
  backtesting, and a web dashboard.
- [`crypto-exchange/`](crypto-exchange/) — CryptoExchange AI v2.0: a crypto
  exchange system prototype with ensemble signal prediction, anomaly
  detection (including funding-rate and cross-exchange divergence),
  VaR/CVaR risk management, paper trading, REST API, and a web dashboard.

Both run on numpy / pandas / FastAPI / uvicorn only, with no paid API keys.
They are research prototypes and sandboxes, not investment advice, and no
real-market validation is claimed. See [DISCLAIMER](DISCLAIMER).

Papers:
- FinExchange AI: https://doi.org/10.5281/zenodo.25721345
- CryptoExchange AI: https://doi.org/10.5281/zenodo.25721401

## Maintenance Status & Disclaimer

This repository is published **as-is for archival and reference purposes only**. It is not actively maintained and will not receive future updates.

- **Issues & Pull Requests:** Not accepted. Bug reports, feature requests, and PRs will not be reviewed or merged.
- **Provenance & Verification:** Code and documentation in this repository include AI-generated content. Real-world physical behavior and safety constraints have not been verified.
- **Liability:** Provided "AS IS" without warranty of any kind. Use, modify, and redistribute at your own risk. You are free to fork this repository and continue development independently.
- **License:** Apache License 2.0
