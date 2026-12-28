"""FinExchange AI 統合単体テスト。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fin_exchange_ai.ai_engine import ExchangeAIEngine, ExecutionPlanner
from fin_exchange_ai.assistant import FinExchangeAssistant
from fin_exchange_ai.backtest import run_backtest
from fin_exchange_ai.config import Settings
from fin_exchange_ai.features import compute_features
from fin_exchange_ai.fix_protocol import encode_execution_report, encode_new_order_single, parse_fix_message
from fin_exchange_ai.market_data import generate_market_data
from fin_exchange_ai.models import Order, OrderStatus, OrderType, Side
from fin_exchange_ai.orderbook import OrderBook, seed_demo_orderbook
from fin_exchange_ai.risk_controls import PreTradeRiskEngine
from fin_exchange_ai.storage import AuditStorage
from fin_exchange_ai.surveillance import MarketSurveillanceAI


class TestFinExchangeAI(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(db_path=":memory:")
        self.df = generate_market_data("7203.T", bars=320, seed=11, inject_events=True)
        self.feat = compute_features(self.df)

    def test_orderbook_matching_and_smp(self) -> None:
        book = OrderBook("7203.T", self_match_prevention=True)
        o_sell = Order("S1", "CL-A", "7203.T", Side.SELL, OrderType.LIMIT, 200, 2850.0)
        book.submit_order(o_sell)

        # 自己約定はブロックされる
        o_self = Order("B1", "CL-A", "7203.T", Side.BUY, OrderType.LIMIT, 100, 2850.0)
        _, fills_self = book.submit_order(o_self)
        self.assertEqual(len(fills_self), 0)
        self.assertEqual(book.smp_blocked_count, 1)

        # 他顧客との約定は成立
        o_buy = Order("B2", "CL-B", "7203.T", Side.BUY, OrderType.LIMIT, 150, 2850.0)
        o_buy, fills = book.submit_order(o_buy)
        self.assertEqual(len(fills), 1)
        self.assertEqual(o_buy.status, OrderStatus.FILLED)
        self.assertEqual(o_buy.filled_qty, 150)

    def test_fix_encode_decode(self) -> None:
        o = Order("ORD-1", "DESK-1", "7203.T", Side.BUY, OrderType.LIMIT, 100, 2850.0)
        raw_d = encode_new_order_single(o)
        parsed = parse_fix_message(raw_d)
        self.assertEqual(parsed["35"], "D")
        self.assertEqual(parsed["55"], "7203.T")
        o.status = OrderStatus.FILLED
        o.filled_qty = 100
        o.avg_fill_price = 2850.0
        raw_8 = encode_execution_report(o)
        parsed_8 = parse_fix_message(raw_8)
        self.assertEqual(parsed_8["35"], "8")
        self.assertEqual(parsed_8["39"], "2")

    def test_fat_finger_and_kill_switch(self) -> None:
        risk = PreTradeRiskEngine(self.settings)
        ok, msg = risk.check_pre_trade_order("7203.T", Side.BUY, 100, 3500.0, 2850.0, 100_000_000.0)
        self.assertFalse(ok)
        self.assertIn("ファットフィンガー", msg)

        risk.update_portfolio_risk(85_000_000.0, 0.0)
        self.assertTrue(risk.status.kill_switch_active)

    def test_surveillance_detects_spoofing_and_wash(self) -> None:
        surv = MarketSurveillanceAI(self.settings)
        alerts = surv.scan_dataframe(self.feat)
        types = {a.alert_type for a in alerts}
        self.assertIn("SPOOFING_LAYERING_SUSPECT", types)

        wash = surv.detect_wash_trades(
            [{"timestamp": "2026-01-01T00:00:00Z", "symbol": "7203.T", "buyer_id": "X", "seller_id": "X", "price": 2850, "quantity": 100}]
        )
        self.assertEqual(len(wash), 1)
        self.assertEqual(wash[0].alert_type, "WASH_TRADE_SELF_MATCH")

    def test_audit_hash_chain_and_tamper_detection(self) -> None:
        st = AuditStorage(":memory:")
        st.append_audit("ORDER", "注文1", {"id": 1})
        st.append_audit("ORDER", "注文2", {"id": 2})
        ok, count, _ = st.verify_audit_chain()
        self.assertTrue(ok)
        self.assertEqual(count, 2)

        # 改ざんシミュレーション
        st.conn.execute("UPDATE audit_chain SET message='TAMPERED' WHERE id=1")
        st.conn.commit()
        ok2, _, detail = st.verify_audit_chain()
        self.assertFalse(ok2)
        self.assertIn("改ざん", detail)
        st.close()

    def test_twap_and_backtest_and_assistant(self) -> None:
        plan = ExecutionPlanner.plan_twap("7203.T", "BUY", 10_000, duration_minutes=60, slices=5)
        self.assertEqual(len(plan["schedule"]), 5)
        self.assertAlmostEqual(sum(s["quantity"] for s in plan["schedule"]), 10_000, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            report, _, _ = run_backtest(self.df, self.settings, export_dir=tmp)
            self.assertEqual(report.symbol, "7203.T")
            self.assertTrue((Path(tmp) / "report_7203_T.json").exists())

        st = AuditStorage(":memory:")
        risk = PreTradeRiskEngine(self.settings)
        books = {"7203.T": seed_demo_orderbook("7203.T", 2850.0, 1.0, 100.0)}
        asst = FinExchangeAssistant(risk, st, books)
        res = asst.answer("板状況を教えて")
        self.assertEqual(res["intent"], "orderbook")
        st.close()


if __name__ == "__main__":
    unittest.main()
