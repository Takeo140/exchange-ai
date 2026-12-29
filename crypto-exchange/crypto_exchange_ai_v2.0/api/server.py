"""FastAPI REST API サーバー v2.0。3モデルアンサンブル説明・VaR/CVaR・モンテカルロ検証対応。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from crypto_exchange_ai import __version__
from crypto_exchange_ai.ai_engine import AIEngine
from crypto_exchange_ai.anomaly_detector import AnomalyDetector
from crypto_exchange_ai.assistant import ExchangeAssistant
from crypto_exchange_ai.backtest import run_backtest, run_monte_carlo_stress
from crypto_exchange_ai.config import Settings
from crypto_exchange_ai.execution import PaperBroker
from crypto_exchange_ai.features import compute_features
from crypto_exchange_ai.market_data import generate_synthetic_market_data
from crypto_exchange_ai.models import Side, SignalAction
from crypto_exchange_ai.risk_manager import RiskManager
from crypto_exchange_ai.storage import Storage


class BacktestRequest(BaseModel):
    symbol: str = "BTC/USDT"
    bars: int = Field(default=600, ge=150, le=5000)
    seed: int = 42
    train_ratio: float = Field(default=0.45, ge=0.2, le=0.8)
    retrain_every_bars: int = Field(default=120, ge=0, le=1000)


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)


class KillSwitchRequest(BaseModel):
    active: bool
    reason: str = "手動操作"


class ExchangeRuntime:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.storage = Storage(self.settings.db_path)
        self.broker = PaperBroker(self.settings)
        self.risk = RiskManager(self.settings)
        self.detector = AnomalyDetector(self.settings)
        self.ai = AIEngine(self.settings)
        self.assistant = ExchangeAssistant(self.broker, self.risk, self.storage)
        self.mark_prices: Dict[str, float] = {}
        self.cursor: int = 220
        self.market_dfs: Dict[str, object] = {}
        self.equity_history: List[float] = [self.settings.initial_cash]
        self.return_history: List[float] = []

        for idx, sym in enumerate(self.settings.symbols):
            raw = generate_synthetic_market_data(symbol=sym, bars=700, seed=42 + idx)
            feat = compute_features(raw)
            self.market_dfs[sym] = feat
            self.mark_prices[sym] = float(feat.iloc[self.cursor]["close"])
            if idx == 0:
                self.ai.train(feat.iloc[:200])

    def step(self) -> Dict[str, object]:
        self.cursor += 1
        executed_orders, signals_out, anomalies_out = [], [], []

        for sym, feat in self.market_dfs.items():
            if self.cursor >= len(feat):
                self.cursor = 220
            row = feat.iloc[self.cursor]
            price, ts = float(row["close"]), str(row["timestamp"])
            self.mark_prices[sym] = price

            alerts = self.detector.inspect_bar(row)
            for alert in alerts:
                self.storage.save_anomaly(alert)
                anomalies_out.append(alert.to_dict())

            sig = self.ai.generate_signal(row)
            self.storage.save_signal(sig)
            signals_out.append(sig.to_dict())

            eq = self.broker.total_equity(self.mark_prices)
            exp = self.broker.total_exposure_notional(self.mark_prices)
            self.risk.update_equity(eq, exp, self.return_history[-90:])

            pos = self.broker.get_position(sym)
            critical = any(a.severity.value == "CRITICAL" for a in alerts)

            if sig.action == SignalAction.BUY and pos.quantity == 0 and not critical:
                qty = self.risk.calculate_order_quantity(sig, eq, self.broker.cash, exp)
                ok, _ = self.risk.validate_order(sym, Side.BUY, qty, price, eq, pos.quantity)
                if ok and qty > 0:
                    order = self.broker.execute_market_order(
                        ts, sym, Side.BUY, qty, price, sig.stop_loss, sig.take_profit, f"AI_BUY_v2({sig.confidence:.2f})"
                    )
                    self.storage.save_order(order)
                    executed_orders.append(order.to_dict())
            elif sig.action == SignalAction.SELL and pos.quantity > 0:
                order = self.broker.execute_market_order(ts, sym, Side.SELL, pos.quantity, price, reason=f"AI_SELL_v2({sig.confidence:.2f})")
                self.storage.save_order(order)
                executed_orders.append(order.to_dict())

        eq_end = self.broker.total_equity(self.mark_prices)
        prev = self.equity_history[-1]
        if prev > 0:
            self.return_history.append((eq_end - prev) / prev)
        self.equity_history.append(eq_end)

        return {
            "cursor": self.cursor,
            "portfolio": self.broker.snapshot(self.mark_prices),
            "risk": self.risk.extended_status(),
            "explain": self.ai.last_model_breakdown,
            "signals": signals_out,
            "anomalies": anomalies_out,
            "orders": executed_orders,
        }


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    app = FastAPI(title="CryptoExchange AI API v2.0", version=__version__)
    runtime = ExchangeRuntime(settings)
    app.state.runtime = runtime
    static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/")
    def index():
        return FileResponse(static_index) if static_index.exists() else {"service": "CryptoExchange AI", "version": __version__}

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "environment": runtime.settings.environment, "live_trading_enabled": runtime.settings.live_trading_enabled}

    @app.get("/api/v1/portfolio")
    def get_portfolio():
        return {"portfolio": runtime.broker.snapshot(runtime.mark_prices), "risk": runtime.risk.extended_status(), "mark_prices": runtime.mark_prices}

    @app.get("/api/v1/explain/latest")
    def explain_latest():
        return {"explain": runtime.ai.last_model_breakdown}

    @app.get("/api/v1/risk/metrics")
    def risk_metrics():
        return {"risk": runtime.risk.extended_status()}

    @app.get("/api/v1/signals")
    def get_signals(limit: int = 30):
        return {"signals": runtime.storage.list_signals(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/orders")
    def get_orders(limit: int = 30):
        return {"orders": runtime.storage.list_orders(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/anomalies")
    def get_anomalies(limit: int = 30):
        return {"anomalies": runtime.storage.list_anomalies(limit=min(max(limit, 1), 200))}

    @app.post("/api/v1/paper/step")
    def paper_step():
        return runtime.step()

    @app.post("/api/v1/backtest")
    def run_backtest_endpoint(req: BacktestRequest):
        df = generate_synthetic_market_data(symbol=req.symbol, bars=req.bars, seed=req.seed)
        summary, eq_df, anomalies = run_backtest(
            df, runtime.settings, train_ratio=req.train_ratio, retrain_every_bars=req.retrain_every_bars, export_dir=runtime.settings.output_dir
        )
        stress = run_monte_carlo_stress(eq_df["equity"].pct_change().fillna(0.0).to_numpy(), runtime.settings.initial_cash)
        runtime.storage.log_audit("BACKTEST", f"{req.symbol} v2.0 バックテスト完了", summary.to_dict())
        return {"summary": summary.to_dict(), "stress_test": stress, "recent_anomalies": anomalies[-5:]}

    @app.post("/api/v1/assistant/query")
    def assistant_query(req: AssistantQueryRequest):
        return runtime.assistant.answer(req.query, runtime.mark_prices)

    @app.post("/api/v1/risk/kill-switch")
    def set_kill_switch(req: KillSwitchRequest):
        if req.active:
            runtime.risk.trigger_kill_switch(req.reason)
            runtime.storage.log_audit("RISK", f"キルスイッチ発動: {req.reason}")
        else:
            runtime.risk.release_kill_switch()
            runtime.storage.log_audit("RISK", "キルスイッチ解除")
        return {"risk": runtime.risk.extended_status()}

    @app.on_event("shutdown")
    def on_shutdown():
        try:
            runtime.storage.close()
        except Exception:
            pass

    return app


app = create_app()
