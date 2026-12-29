"""CryptoExchange AI v2.0 統合単体テスト。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from crypto_exchange_ai.ai_engine import AIEngine
from crypto_exchange_ai.anomaly_detector import AnomalyDetector
from crypto_exchange_ai.assistant import ExchangeAssistant
from crypto_exchange_ai.backtest import run_backtest, run_monte_carlo_stress
from crypto_exchange_ai.config import Settings
from crypto_exchange_ai.execution import LiveExchangeAdapter, PaperBroker
from crypto_exchange_ai.features import FEATURE_COLUMNS, compute_features
from crypto_exchange_ai.market_data import generate_synthetic_market_data
from crypto_exchange_ai.models import Side
from crypto_exchange_ai.risk_manager import RiskManager
from crypto_exchange_ai.storage import Storage


class TestCryptoExchangeAIv2(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(db_path=":memory:", initial_cash=100_000.0)
        self.df_raw = generate_synthetic_market_data("BTC/USDT", bars=340, seed=7, inject_anomalies=True)
        self.df_feat = compute_features(self.df_raw)

    def test_features_no_nan(self) -> None:
        self.assertFalse(self.df_feat[FEATURE_COLUMNS].isna().any().any())

    def test_ensemble_train_explain_and_persist(self) -> None:
        ai = AIEngine(self.settings)
        metrics = ai.train(self.df_feat.iloc[:220])
        self.assertIn("brier_score", metrics)
        self.assertIn("mlp_train_accuracy", metrics)
        self.assertIn("nb_train_accuracy", metrics)

        sig = ai.generate_signal(self.df_feat.iloc[230])
        self.assertIn(sig.action.value, {"BUY", "SELL", "HOLD"})
        self.assertIn("top_contributions", ai.last_model_breakdown)
        self.assertGreater(len(ai.last_model_breakdown["top_contributions"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            p = str(Path(tmp) / "ens.json")
            ai.save_ensemble(p)
            ai2 = AIEngine(self.settings)
            ai2.load_ensemble(p)
            s1 = ai.generate_signal(self.df_feat.iloc[230])
            s2 = ai2.generate_signal(self.df_feat.iloc[230])
            self.assertAlmostEqual(s1.ml_prob_up, s2.ml_prob_up, places=4)

    def test_crypto_surveillance_v2(self) -> None:
        d = AnomalyDetector(self.settings)
        self.assertGreater(len(d.scan_dataframe(self.df_feat)), 0)
        self.assertEqual(len(d.detect_funding_squeeze("t", "BTC/USDT", 0.004)), 1)
        self.assertEqual(len(d.detect_cross_venue_dislocation("t", "BTC/USDT", {"A": 90000, "B": 91000})), 1)
        self.assertEqual(len(d.detect_wash_trades([{"timestamp": "t", "symbol": "BTC/USDT", "buyer_id": "U1", "seller_id": "U1", "quantity": 1, "price": 90000}])), 1)

    def test_risk_var_and_kill_switch(self) -> None:
        r = RiskManager(self.settings)
        res = r.compute_var_metrics(list(np.random.default_rng(1).normal(0, 0.02, 100)))
        self.assertGreater(res["cvar_95_pct"], 0.0)
        r.update_equity(80_000.0, 0.0)
        self.assertTrue(r.status.kill_switch_active)
        ok, _ = r.validate_order("BTC/USDT", Side.BUY, 0.1, 90000.0, 80_000.0, 0.0)
        self.assertFalse(ok)

    def test_paper_broker_and_live_lock(self) -> None:
        broker = PaperBroker(self.settings)
        self.assertEqual(broker.execute_market_order("t", "BTC/USDT", Side.BUY, 0.2, 50_000.0).status.value, "FILLED")
        self.assertEqual(broker.execute_market_order("t", "BTC/USDT", Side.SELL, 0.2, 52_000.0).status.value, "FILLED")
        with self.assertRaises(PermissionError):
            LiveExchangeAdapter(self.settings)

    def test_walk_forward_backtest_and_monte_carlo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary, eq_df, _ = run_backtest(self.df_raw, self.settings, retrain_every_bars=100, export_dir=tmp)
            self.assertGreaterEqual(summary.walk_forward_retrains, 1)
            self.assertTrue((Path(tmp) / "stress_BTC_USDT.json").exists())
            stress = run_monte_carlo_stress(eq_df["equity"].pct_change().fillna(0.0).to_numpy(), 100_000.0, sims=50)
            self.assertIn("p05_final_equity", stress)

    def test_storage_and_assistant(self) -> None:
        st = Storage(":memory:")
        asst = ExchangeAssistant(PaperBroker(self.settings), RiskManager(self.settings), st)
        self.assertEqual(asst.answer("残高を教えて", {"BTC/USDT": 90_000.0})["intent"], "portfolio_status")
        st.close()


if __name__ == "__main__":
    unittest.main()
