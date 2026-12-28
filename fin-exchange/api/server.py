"""FinExchange AI FastAPI サーバー。板マッチング・監視・リスク審査・FIX・TWAP・監査ログ検証API。"""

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
from fin_exchange_ai.fix_protocol import encode_execution_report, encode_new_order_single
from fin_exchange_ai.market_data import generate_market_data
from fin_exchange_ai.models import Order, OrderType, Side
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


class TwapRequest(BaseModel):
    symbol: str = "7203.T"
    side: Side = Side.BUY
    total_quantity: float = Field(..., gt=0)
    duration_minutes: int = Field(default=60, ge=5, le=480)
    slices: int = Field(default=6, ge=1, le=60)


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
            ref_p = spec.base_price if spec else 1_000.0
            tick = spec.tick_size if spec else 1.0
            lot = spec.lot_size if spec else 100.0
            self.books[sym] = seed_demo_orderbook(sym, ref_p, tick, lot)
            df = generate_market_data(sym, bars=600, seed=100 + i)
            feat = compute_features(df)
            self.market_dfs[sym] = feat
            if i == 0:
                self.ai.train(feat.iloc[:190])

        self.assistant = FinExchangeAssistant(self.risk, self.storage, self.books)
        self.storage.append_audit("SYSTEM", "FinExchange AI ランタイム起動", {"symbols": self.settings.symbols})

    def step_market(self) -> Dict[str, object]:
        self.cursor += 1
        sigs: List[Dict[str, object]] = []
        alerts_out: List[Dict[str, object]] = []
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
        return {"cursor": self.cursor, "signals": sigs, "alerts": alerts_out}


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    app = FastAPI(
        title="FinExchange AI API",
        version=__version__,
        description="金融・証券取引所向け AI プラットフォーム（板マッチング・市場監視・SEC/MiFIDリスク審査・FIX・監査ログ）",
    )
    rt = RuntimeState(settings)
    app.state.runtime = rt
    static_index = Path(__file__).resolve().parent.parent / "static" / "index.html"

    @app.get("/")
    def index():
        if static_index.exists():
            return FileResponse(static_index)
        return {"service": "FinExchange AI", "version": __version__}

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "environment": rt.settings.environment,
            "live_routing_enabled": rt.settings.live_routing_enabled,
        }

    @app.get("/api/v1/instruments")
    def list_instruments():
        return {"instruments": [DEFAULT_INSTRUMENTS[s].__dict__ for s in rt.settings.symbols if s in DEFAULT_INSTRUMENTS]}

    @app.get("/api/v1/orderbook/{symbol:path}")
    def get_orderbook(symbol: str, levels: int = 5):
        book = rt.books.get(symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {symbol}")
        return book.depth(levels=min(max(levels, 1), 10))

    @app.post("/api/v1/orders")
    def submit_order(req: SubmitOrderRequest):
        book = rt.books.get(req.symbol)
        if not book:
            raise HTTPException(status_code=404, detail=f"銘柄が見つかりません: {req.symbol}")
        ref_price = book.mid_price() or req.price
        ok, reason = rt.risk.check_pre_trade_order(
            req.symbol, req.side, req.quantity, req.price, ref_price, rt.settings.initial_cash
        )
        order = Order(
            order_id=f"ORD-{uuid.uuid4().hex[:10].upper()}",
            client_id=req.client_id,
            symbol=req.symbol,
            side=req.side,
            order_type=req.order_type,
            quantity=req.quantity,
            price=req.price,
            reason=reason,
        )
        fix_in = encode_new_order_single(order)
        if not ok:
            from fin_exchange_ai.models import OrderStatus

            order.status = OrderStatus.REJECTED
            rt.storage.save_order(order)
            return {"order": order.to_dict(), "fills": [], "fix_in": fix_in, "fix_out": encode_execution_report(order)}

        updated, fills = book.submit_order(order)
        rt.storage.save_order(updated)
        return {
            "order": updated.to_dict(),
            "fills": [f.to_dict() for f in fills],
            "fix_in": fix_in,
            "fix_out": encode_execution_report(updated),
            "book_depth": book.depth(5),
        }

    @app.post("/api/v1/execution/twap")
    def plan_twap(req: TwapRequest):
        return ExecutionPlanner.plan_twap(
            symbol=req.symbol,
            side=req.side.value,
            total_quantity=req.total_quantity,
            duration_minutes=req.duration_minutes,
            slices=req.slices,
        )

    @app.post("/api/v1/market/step")
    def market_step():
        return rt.step_market()

    @app.get("/api/v1/surveillance/alerts")
    def list_alerts(limit: int = 20):
        return {"alerts": rt.storage.list_alerts(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/signals")
    def list_signals(limit: int = 20):
        return {"signals": rt.storage.list_signals(limit=min(max(limit, 1), 200))}

    @app.get("/api/v1/audit/verify")
    def verify_audit():
        ok, count, msg = rt.storage.verify_audit_chain()
        return {"valid": ok, "records": count, "detail": msg}

    @app.post("/api/v1/backtest")
    def run_bt(req: BacktestRequest):
        df = generate_market_data(req.symbol, bars=req.bars, seed=req.seed)
        report, _, alerts = run_backtest(df, rt.settings, export_dir=rt.settings.output_dir)
        rt.storage.append_audit("BACKTEST", f"{req.symbol} バックテスト実行", report.to_dict())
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
