"""FinExchange AI v2.0 統合単体テスト。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fin_exchange_ai.ai_engine import ExchangeAIEngine, ExecutionPlanner
from fin_exchange_ai.assistant import FinExchangeAssistant
from fin_exchange_ai.backtest import run_backtest
from fin_exchange_ai.config import Settings
from fin_exchange_ai.features import compute_features
from fin_exchange_ai.fix_protocol import (
    encode_cancel_request,
    encode_execution_report,
    encode_new_order_single,
    parse_fix_message,
    verify_checksum,
)
from fin_exchange_ai.market_data import generate_market_data
from fin_exchange_ai.models import Order, OrderStatus, OrderType, Side
from fin_exchange_ai.orderbook import OrderBook, seed_demo_orderbook
from fin_exchange_ai.risk_controls import PreTradeRiskEngine
from fin_exchange_ai.storage import AuditStorage
from fin_exchange_ai.surveillance import MarketSurveillanceAI


class TestFinExchangeAIv2(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(db_path=":memory:")
        self.df = generate_market_data("7203.T", bars=320, seed=11, inject_events=True)
        self.feat = compute_features(self.df)

    def test_orderbook_matching_smp_auction_and_mass_cancel(self) -> None:
        book = OrderBook("7203.T", self_match_prevention=True)
        book.submit_order(Order("S1", "CL-A", "7203.T", Side.SELL, OrderType.LIMIT, 200, 2850.0))
        _, f_self = book.submit_order(Order("B1", "CL-A", "7203.T", Side.BUY, OrderType.LIMIT, 100, 2850.0))
        self.assertEqual(len(f_self), 0)
        self.assertEqual(book.smp_blocked_count, 1)

        # 板寄せテスト（別銘柄でクロス板）
        auc = OrderBook("9984.T")
        auc.queue_for_auction(Order("AB1", "C1", "9984.T", Side.BUY, OrderType.LIMIT, 300, 9410.0))
        auc.queue_for_auction(Order("AS1", "C2", "9984.T", Side.SELL, OrderType.LIMIT, 200, 9400.0))
        res = auc.solve_call_auction()
        self.assertEqual(res["executable_volume"], 200.0)
        self.assertIsNotNone(res["clearing_price"])

        removed = book.mass_cancel_client("CL-A")
        self.assertGreaterEqual(removed, 1)

    def test_fix_v2_cancel_and_checksum(self) -> None:
        o = Order("ORD-1", "DESK-1", "7203.T", Side.BUY, OrderType.LIMIT, 100, 2850.0)
        raw_d = encode_new_order_single(o)
        self.assertTrue(verify_checksum(raw_d))
        o.status = OrderStatus.FILLED
        raw_8 = encode_execution_report(o)
        self.assertTrue(verify_checksum(raw_8))
        raw_f = encode_cancel_request("ORD-1", "CXL-1", "7203.T", Side.BUY)
        self.assertTrue(verify_checksum(raw_f))
        self.assertEqual(parse_fix_message(raw_f)["35"], "F")

    def test_ensemble_vwap_and_explain(self) -> None:
        ai = ExchangeAIEngine(self.settings)
        metrics = ai.train(self.feat.iloc[:200])
        self.assertIn("brier_score", metrics)
        self.assertIn("mlp_train_accuracy", metrics)
        sig = ai.generate_signal(self.feat.iloc[210])
        self.assertIn(sig.action.value, {"BUY", "SELL", "HOLD"})
        self.assertIn("top_contributions", ai.last_explain)

        vwap = ExecutionPlanner.plan_vwap("7203.T", "BUY", 10_000, slices=6)
        self.assertEqual(vwap["algo"], "VWAP_U_CURVE")
        self.assertAlmostEqual(sum(s["quantity"] for s in vwap["schedule"]), 10_000, delta=1.0)

    def test_stress_scenarios_and_risk(self) -> None:
        risk = PreTradeRiskEngine(self.settings)
        sc = risk.run_stress_scenarios(100_000_000.0, 50_000_000.0)
        self.assertIn("flash_crash_10pct", sc)
        self.assertEqual(sc["flash_crash_10pct"]["estimated_pnl"], -5_000_000.0)
        ok, _ = risk.check_pre_trade_order("7203.T", Side.BUY, 100, 3500.0, 2850.0, 100_000_000.0)
        self.assertFalse(ok)

    def test_surveillance_v2_and_audit_chain(self) -> None:
        surv = MarketSurveillanceAI(self.settings)
        types = {a.alert_type for a in surv.scan_dataframe(self.feat)}
        self.assertIn("SPOOFING_LAYERING_SUSPECT", types)
        mtc = surv.detect_mark_the_close("t", "7203.T", 0.35, 0.03)
        self.assertEqual(mtc[0].alert_type, "MARK_THE_CLOSE_SUSPECT")

        st = AuditStorage(":memory:")
        st.append_audit("ORDER", "注文1", {"id": 1})
        self.assertTrue(st.verify_audit_chain()[0])
        st.conn.execute("UPDATE audit_chain SET message='TAMPERED' WHERE id=1")
        st.conn.commit()
        self.assertFalse(st.verify_audit_chain()[0])
        st.close()

    def test_backtest_and_assistant(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report, _, _ = run_backtest(self.df, self.settings, export_dir=tmp)
            self.assertEqual(report.symbol, "7203.T")
            self.assertTrue((Path(tmp) / "report_7203_T.json").exists())
        st = AuditStorage(":memory:")
        asst = FinExchangeAssistant(PreTradeRiskEngine(self.settings), st, {"7203.T": seed_demo_orderbook("7203.T", 2850.0)})
        self.assertEqual(asst.answer("板状況を教えて")["intent"], "orderbook")
        st.close()


if __name__ == "__main__":
    unittest.main()
