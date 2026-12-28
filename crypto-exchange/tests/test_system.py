"""CryptoExchange AI 統合単体テスト（標準 unittest）。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from crypto_exchange_ai.ai_engine import AIEngine, LogisticSignalModel
from crypto_exchange_ai.anomaly_detector import AnomalyDetector
from crypto_exchange_ai.assistant import ExchangeAssistant
from crypto_exchange_ai.backtest import run_backtest
from crypto_exchange_ai.config import Settings
from crypto_exchange_ai.execution import LiveExchangeAdapter, PaperBroker
from crypto_exchange_ai.features import FEATURE_COLUMNS, compute_features
from crypto_exchange_ai.market_data import generate_synthetic_market_data
from crypto_exchange_ai.models import Side
from crypto_exchange_ai.risk_manager import RiskManager
from crypto_exchange_ai.storage import Storage


class TestCryptoExchangeAI(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(db_path=":memory:", initial_cash=100_000.0)
        self.df_raw = generate_synthetic_market_data("BTC/USDT", bars=320, seed=7, inject_anomalies=True)
        self.df_feat = compute_features(self.df_raw)

    def test_features_columns_and_no_nan(self) -> None:
        for col in FEATURE_COLUMNS:
            self.assertIn(col, self.df_feat.columns)
        self.assertFalse(self.df_feat[FEATURE_COLUMNS].isna().any().any())

    def test_ai_train_predict_and_save_load(self) -> None:
        ai = AIEngine(self.settings)
        metrics = ai.train(self.df_feat.iloc[:220])
        self.assertTrue(ai.model.trained)
        self.assertGreaterEqual(metrics["train_accuracy"], 0.0)
        self.assertLessEqual(metrics["train_accuracy"], 1.0)

        sig = ai.generate_signal(self.df_feat.iloc[230])
        self.assertIn(sig.action.value, {"BUY", "SELL", "HOLD"})
        self.assertGreaterEqual(sig.confidence, 0.0)
        self.assertLessEqual(sig.confidence, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "model.json")
            ai.model.save(p)
            loaded = LogisticSignalModel.load(p)
            self.assertTrue(loaded.trained)
            p1 = ai.model.predict_proba_up(self.df_feat.iloc[230])
            p2 = loaded.predict_proba_up(self.df_feat.iloc[230])
            self.assertAlmostEqual(p1, p2, places=6)

    def test_anomaly_and_wash_trade_detection(self) -> None:
        detector = AnomalyDetector(self.settings)
        alerts = detector.scan_dataframe(self.df_feat)
        self.assertGreater(len(alerts), 0)

        wash = detector.detect_wash_trades(
            [{"timestamp": "2026-01-01T00:00:00Z", "symbol": "BTC/USDT", "buyer_id": "A", "seller_id": "A", "quantity": 1.0, "price": 90000.0}]
        )
        self.assertEqual(len(wash), 1)
        self.assertEqual(wash[0].alert_type, "WASH_TRADE_SELF_MATCH")

    def test_risk_kill_switch_blocks_buy(self) -> None:
        risk = RiskManager(self.settings)
        risk.update_equity(80_000.0, 0.0)  # 20% ドローダウン (> 15%)
        self.assertTrue(risk.status.kill_switch_active)
        ok, reason = risk.validate_order("BTC/USDT", Side.BUY, 0.1, 90_000.0, 80_000.0, 0.0)
        self.assertFalse(ok)
        self.assertIn("キルスイッチ", reason)

    def test_paper_broker_buy_sell_and_live_lock(self) -> None:
        broker = PaperBroker(self.settings)
        o_buy = broker.execute_market_order("2026-01-01T00:00:00Z", "BTC/USDT", Side.BUY, 0.2, 50_000.0)
        self.assertEqual(o_buy.status.value, "FILLED")
        self.assertGreater(broker.get_position("BTC/USDT").quantity, 0.0)

        o_sell = broker.execute_market_order("2026-01-01T01:00:00Z", "BTC/USDT", Side.SELL, 0.2, 52_000.0)
        self.assertEqual(o_sell.status.value, "FILLED")
        self.assertEqual(broker.get_position("BTC/USDT").quantity, 0.0)
        self.assertGreater(broker.total_fees_paid, 0.0)

        with self.assertRaises(PermissionError):
            LiveExchangeAdapter(self.settings)

    def test_backtest_runs_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary, eq_df, _ = run_backtest(self.df_raw, self.settings, export_dir=tmp)
            self.assertEqual(len(eq_df), summary.bars_tested)
            self.assertTrue((Path(tmp) / "summary_BTC_USDT.json").exists())
            self.assertTrue((Path(tmp) / "equity_BTC_USDT.csv").exists())

    def test_storage_and_assistant(self) -> None:
        storage = Storage(":memory:")
        broker = PaperBroker(self.settings)
        risk = RiskManager(self.settings)
        ai = AIEngine(self.settings)
        ai.train(self.df_feat.iloc[:200])
        sig = ai.generate_signal(self.df_feat.iloc[210])
        storage.save_signal(sig)

        assistant = ExchangeAssistant(broker, risk, storage)
        res_bal = assistant.answer("残高を教えて", {"BTC/USDT": 90_000.0})
        self.assertEqual(res_bal["intent"], "portfolio_status")
        res_sig = assistant.answer("最新シグナルは？", {"BTC/USDT": 90_000.0})
        self.assertEqual(res_sig["intent"], "signals")
        storage.close()


if __name__ == "__main__":
    unittest.main()
