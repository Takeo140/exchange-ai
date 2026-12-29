"""FinExchange AI FastAPI サーバー v2.0（板寄せ・VWAP・ストレス検証・FIX取消・監査チェーン）。"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from fin_exchange_ai import __version__
from fin_exchange_ai.ai_engine import ExchangeAIEngine, ExecutionPlanner
from fin_exchange_ai.assistant import FinExchangeAssistant
from fin_exchange_ai.backtest import run_backtest
from fin_exchange_ai.config import DEFAULT_INSTRUMENTS, Settings
from fin_exchange_ai.features import compute_features
from fin_exchange_ai.fix_protocol import encode_cancel_request, encode_execution_report, encode_new_order_single
from fin_exchange_ai.market_data import generate_market_data
from fin_exchange_ai.models import Order, OrderStatus, OrderType, Side
from fin_exchange_ai.orderbook import OrderBook, seed_demo_orderbook
from fin_exchange_ai.risk_controls import PreTradeRiskEngine
from fin_exchange_ai.storage import AuditStorage
from fin_exchange_ai.surveillance import MarketSurveillanceAI


class SubmitOrderRequest(BaseModel):
    client_id: str = "DESK-01"
    symbol: str = "7203.T"
    side: Side = Side.BUY
    order_type: OrderType = OrderType.LIMIT
    quantity: float = Field(..., gt=0)
    price: float = Field(..., gt=0)


class CancelOrderRequest(BaseModel):
    order_id: str
    symbol: str = "7203.T"
    side: Side = Side.BUY


class ExecPlanRequest(BaseModel):
    symbol: str = "7203.T"
    side: Side = Side.BUY
    total_quantity: float = Field(..., gt=0)
    duration_minutes: int = Field(default=60, ge=5, le=480)
    slices: int = Field(default=6, ge=2, le=60)


class StressRequest(BaseModel):
    equity: float = Field(default=100_000_000.0, gt=0)
    gross_exposure: float = Field(default=60_000_000.0, ge=0)


class BacktestRequest(BaseModel):
    symbol: str = "7203.T"
    bars: int = Field(default=500, ge=150, le=5000)
    seed: int = 42


class AssistantRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)


class KillSwitchRequest(BaseModel):
    active: bool
    reason: str = "オペレーター手動操作"


class RuntimeState:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.storage = AuditStorage(self.settings.db_path)
        self.risk = PreTradeRiskEngine(self.settings)
        self.surveillance = MarketSurveillanceAI(self.settings)
        self.ai = ExchangeAIEngine(self.settings)
        self.books: Dict[str, OrderBook] = {}
        self.market_dfs: Dict[str, object] = {}
        self.cursor: int = 200

        for i, sym in enumerate(self.settings.symbols):
            spec = DEFAULT_INSTRUMENTS.get(sym)
            self.books[sym] = seed_demo_orderbook(
                sym, spec.base_price if spec else 1_000.0, spec.tick_size if spec else 1.0, spec.lot_size if spec else 100.0
            )
            feat = compute_features(generate_market_data(sym, bars=600, seed=100 + i))
            self.market_dfs[sym] = feat
            if i == 0:
                self.ai.train(feat.iloc[:190])

        self.assistant = FinExchangeAssistant(self.risk, self.storage, self.books)
        self.storage.append_audit("SYSTEM", "FinExchange AI v2.0 ランタイム起動", {"symbols": self.settings.symbols})

    def step_market(self) -> Dict[str, object]:
        self.cursor += 1
        sigs, alerts_out = [], []
        for sym, feat in self.market_dfs.items():
            if self.cursor >= len(feat):
                self.cursor = 200
            row = feat.iloc[self.cursor]
            sig = self.ai.generate_signal(row)
            self.storage.save_signal(sig)
            sigs.append(sig.to_dict())
            for alert in self.surveillance.inspect_bar(row):
                self.storage.save_alert(alert)
                alerts_out.append(alert.to_dict())
        return {"cursor": self.cursor, "explain": self.ai.last_explain, "signals": sigs, "alerts": alerts_out}


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    app = FastAPI(title="FinExchange AI API v2.0", version=__version__)
    rt = RuntimeState(settings)
    app.state.runtime = rt
    static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/")
    def index():
        return FileResponse(static_index) if static_index.exists() else {"service": "FinExchange AI", "version": __version__}

    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "environment": rt.settings.environment, "live_routing_enabled": rt.settings.live_routing_enabled}

    @app.get("/api/v1/instruments")
    def list_instruments():
        return {"instruments": [DEFAULT_INSTRUMENTS[s].__dict__ for s in rt.settings.symbols if s in DEFAULT_INSTRUMENTS]}

    @app.get("/api/v1/orderbook/{symbol:path}")
    def get_orderbook(symbol: str, levels: int = 5):
        book = rt.books.get(symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {symbol}")
        return book.depth(levels=min(max(levels, 1), 10))

    @app.get("/api/v1/auction/solve/{symbol:path}")
    def solve_auction(symbol: str):
        book = rt.books.get(symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {symbol}")
        return book.solve_call_auction()

    @app.post("/api/v1/orders")
    def submit_order(req: SubmitOrderRequest):
        book = rt.books.get(req.symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {req.symbol}")
        ref_price = book.mid_price() or req.price
        ok, reason = rt.risk.check_pre_trade_order(req.symbol, req.side, req.quantity, req.price, ref_price, rt.settings.initial_cash)
        order = Order(
            order_id=f"ORD-{uuid.uuid4().hex[:10].upper()}", client_id=req.client_id,
            symbol=req.symbol, side=req.side, order_type=req.order_type,
            quantity=req.quantity, price=req.price, reason=reason,
        )
        fix_in = encode_new_order_single(order)
        if not ok:
            order.status = OrderStatus.REJECTED
            rt.storage.save_order(order)
            return {"order": order.to_dict(), "fills": [], "fix_in": fix_in, "fix_out": encode_execution_report(order)}
        updated, fills = book.submit_order(order)
        rt.storage.save_order(updated)
        return {"order": updated.to_dict(), "fills": [f.to_dict() for f in fills], "fix_in": fix_in, "fix_out": encode_execution_report(updated), "book_depth": book.depth(5)}

    @app.post("/api/v1/fix/cancel")
    def cancel_order(req: CancelOrderRequest):
        book = rt.books.get(req.symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {req.symbol}")
        removed = book.cancel_order(req.order_id)
        fix_msg = encode_cancel_request(req.order_id, f"CXL-{uuid.uuid4().hex[:8].upper()}", req.symbol, req.side)
        rt.storage.append_audit("CANCEL", f"{req.symbol} order={req.order_id} removed={removed}")
        return {"cancelled": removed, "fix_cancel_request": fix_msg}

    @app.post("/api/v1/execution/twap")
    def plan_twap(req: ExecPlanRequest):
        return ExecutionPlanner.plan_twap(req.symbol, req.side.value, req.total_quantity, req.duration_minutes, req.slices)

    @app.post("/api/v1/execution/vwap")
    def plan_vwap(req: ExecPlanRequest):
        return ExecutionPlanner.plan_vwap(req.symbol, req.side.value, req.total_quantity, req.duration_minutes, req.slices)

    @app.post("/api/v1/risk/stress-test")
    def stress_test(req: StressRequest):
        return {"scenarios": rt.risk.run_stress_scenarios(req.equity, req.gross_exposure)}

    @app.post("/api/v1/market/step")
    def market_step():
        return rt.step_market()

    @app.get("/api/v1/surveillance/alerts")
    def list_alerts(limit: int = 20):
        return {"alerts": rt.storage.list_alerts(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/signals")
    def list_signals(limit: int = 20):
        return {"signals": rt.storage.list_signals(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/explain/latest")
    def explain_latest():
        return {"explain": rt.ai.last_explain}

    @app.get("/api/v1/audit/verify")
    def verify_audit():
        ok, count, msg = rt.storage.verify_audit_chain()
        return {"valid": ok, "records": count, "detail": msg}

    @app.post("/api/v1/backtest")
    def run_bt(req: BacktestRequest):
        report, _, alerts = run_backtest(generate_market_data(req.symbol, bars=req.bars, seed=req.seed), rt.settings, export_dir=rt.settings.output_dir)
        rt.storage.append_audit("BACKTEST", f"{req.symbol} v2.0 バックテスト実行", report.to_dict())
        return {"report": report.to_dict(), "recent_alerts": alerts[-5:]}

    @app.post("/api/v1/assistant/query")
    def ask_assistant(req: AssistantRequest):
        return rt.assistant.answer(req.query)

    @app.post("/api/v1/risk/kill-switch")
    def kill_switch(req: KillSwitchRequest):
        if req.active:
            rt.risk.trigger_kill_switch(req.reason)
            rt.storage.append_audit("RISK", f"キルスイッチ発動: {req.reason}")
        else:
            rt.risk.release_kill_switch()
            rt.storage.append_audit("RISK", "キルスイッチ解除")
        return {"risk": rt.risk.status.to_dict()}

    @app.on_event("shutdown")
    def on_shutdown():
        try:
            rt.storage.close()
        except Exception:
            pass

    return app


app = create_app()
