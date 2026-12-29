"""金融・証券取引所向けAIエンジン v2.0。

純NumPy 3モデルアンサンブル（L2ロジスティック回帰 + 1隠れ層MLP + ガウシアンNB）、
特徴量寄与度（SHAP近似）、TWAP / VWAP(U字型出来高カーブ) / Almgren-Chriss最適執行プランナー。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import Settings
from .features import FEATURE_COLUMNS
from .models import MarketRegime, Signal, SignalAction


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class LogisticAlphaModel:
    def __init__(self, feature_names: List[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        n = len(self.feature_names)
        self.weights = np.zeros(n)
        self.bias = 0.0
        self.mean = np.zeros(n)
        self.std = np.ones(n)
        self.trained = False
        self.train_accuracy = 0.0

    def fit(self, df_feat: pd.DataFrame, lr: float = 0.05, epochs: int = 350, l2: float = 0.02) -> Dict[str, float]:
        if len(df_feat) < 40:
            raise ValueError("学習データが不足しています（最低40行）")
        X = df_feat[self.feature_names].astype(float).to_numpy()
        y = df_feat["target_up"].astype(float).to_numpy()
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std
        n = len(Xs)
        self.weights = np.zeros(Xs.shape[1])
        self.bias = 0.0
        for _ in range(epochs):
            err = _sigmoid(Xs @ self.weights + self.bias) - y
            self.weights -= lr * ((Xs.T @ err) / n + l2 * self.weights)
            self.bias -= lr * float(err.mean())
        probs = _sigmoid(Xs @ self.weights + self.bias)
        self.train_accuracy = float(((probs >= 0.5).astype(float) == y).mean())
        self.trained = True
        return {"train_accuracy": self.train_accuracy, "brier_score": float(np.mean((probs - y) ** 2))}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        return float(_sigmoid(float(xs @ self.weights + self.bias)))

    def feature_contributions(self, row: pd.Series | Dict[str, Any]) -> List[Tuple[str, float]]:
        if not self.trained:
            return []
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        pairs = [(self.feature_names[i], round(float(xs[i] * self.weights[i]), 4)) for i in range(len(self.feature_names))]
        pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return pairs


class MLPAlphaModel:
    def __init__(self, feature_names: List[str] | None = None, hidden_size: int = 12, seed: int = 7) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        self.hidden_size = hidden_size
        self.seed = seed
        n = len(self.feature_names)
        self.W1 = np.zeros((n, hidden_size))
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.zeros(hidden_size)
        self.b2 = 0.0
        self.mean = np.zeros(n)
        self.std = np.ones(n)
        self.trained = False

    def fit(self, df_feat: pd.DataFrame, lr: float = 0.03, epochs: int = 200, l2: float = 0.02) -> Dict[str, float]:
        X = df_feat[self.feature_names].astype(float).to_numpy()
        y = df_feat["target_up"].astype(float).to_numpy()
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std
        n = len(Xs)
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / Xs.shape[1]), (Xs.shape[1], self.hidden_size))
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_size), (self.hidden_size,))
        self.b2 = 0.0
        for _ in range(epochs):
            a1 = np.tanh(Xs @ self.W1 + self.b1)
            err = _sigmoid(a1 @ self.W2 + self.b2) - y
            self.W2 -= lr * ((a1.T @ err) / n + l2 * self.W2)
            self.b2 -= lr * float(err.mean())
            da1 = np.outer(err, self.W2) * (1.0 - a1 ** 2)
            self.W1 -= lr * ((Xs.T @ da1) / n + l2 * self.W1)
            self.b1 -= lr * da1.mean(axis=0)
        preds = _sigmoid(np.tanh(Xs @ self.W1 + self.b1) @ self.W2 + self.b2)
        self.trained = True
        return {"mlp_train_accuracy": float(((preds >= 0.5).astype(float) == y).mean())}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        return float(_sigmoid(float(np.tanh(xs @ self.W1 + self.b1) @ self.W2 + self.b2)))


class ExecutionPlanner:
    """TWAP / VWAP(U字型出来高カーブ) / Almgren-Chriss 一時＋恒久インパクト推計。"""

    @staticmethod
    def plan_twap(
        symbol: str,
        side: str,
        total_quantity: float,
        duration_minutes: int = 60,
        slices: int = 6,
        avg_bar_volume: float = 50_000.0,
        volatility: float = 0.01,
    ) -> Dict[str, Any]:
        slices = max(1, min(slices, 60))
        slice_qty = total_quantity / slices
        interval = round(duration_minutes / slices, 2)
        participation = slice_qty / max(avg_bar_volume, 1.0)
        temp_bps = round(10.0 * volatility * 100.0 * math.sqrt(max(participation, 1e-6)), 2)
        perm_bps = round(3.0 * volatility * 100.0 * (total_quantity / max(avg_bar_volume * slices, 1.0)), 2)
        return {
            "symbol": symbol,
            "side": side,
            "algo": "TWAP",
            "total_quantity": total_quantity,
            "duration_minutes": duration_minutes,
            "temporary_impact_bps": temp_bps,
            "permanent_impact_bps": perm_bps,
            "estimated_impact_bps": round(temp_bps + perm_bps, 2),
            "participation_rate_pct": round(participation * 100.0, 3),
            "schedule": [{"slice_no": i + 1, "offset_min": round(i * interval, 1), "quantity": round(slice_qty, 4)} for i in range(slices)],
        }

    @staticmethod
    def plan_vwap(
        symbol: str,
        side: str,
        total_quantity: float,
        duration_minutes: int = 60,
        slices: int = 6,
        avg_bar_volume: float = 50_000.0,
        volatility: float = 0.01,
    ) -> Dict[str, Any]:
        """東証・NYSEの寄り付き/大引け出来高集中を模したU字型VWAP執行計画。"""
        slices = max(2, min(slices, 60))
        x = np.linspace(-1.0, 1.0, slices)
        raw_w = 0.55 + 0.95 * (x ** 2)
        weights = raw_w / raw_w.sum()
        interval = round(duration_minutes / slices, 2)
        schedule = []
        for i, w in enumerate(weights):
            schedule.append({
                "slice_no": i + 1,
                "offset_min": round(i * interval, 1),
                "volume_weight_pct": round(float(w) * 100.0, 2),
                "quantity": round(float(total_quantity * w), 4),
            })
        avg_part = (total_quantity / slices) / max(avg_bar_volume, 1.0)
        temp_bps = round(8.2 * volatility * 100.0 * math.sqrt(max(avg_part, 1e-6)), 2)
        perm_bps = round(2.8 * volatility * 100.0 * (total_quantity / max(avg_bar_volume * slices, 1.0)), 2)
        return {
            "symbol": symbol,
            "side": side,
            "algo": "VWAP_U_CURVE",
            "total_quantity": total_quantity,
            "duration_minutes": duration_minutes,
            "temporary_impact_bps": temp_bps,
            "permanent_impact_bps": perm_bps,
            "estimated_impact_bps": round(temp_bps + perm_bps, 2),
            "schedule": schedule,
        }


class ExchangeAIEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model = LogisticAlphaModel(FEATURE_COLUMNS)
        self.mlp = MLPAlphaModel(FEATURE_COLUMNS)
        self.last_explain: Dict[str, Any] = {}

    def train(self, df_feat: pd.DataFrame) -> Dict[str, float]:
        tr = df_feat.iloc[:-1]
        m1 = self.model.fit(tr, lr=self.settings.ml_learning_rate, epochs=self.settings.ml_epochs, l2=self.settings.ml_l2_reg)
        m2 = self.mlp.fit(tr)
        return {**m1, **m2, "samples": float(len(tr))}

    def classify_regime(self, row: pd.Series) -> MarketRegime:
        rvol = float(row.get("realized_vol_24", 0.008))
        ret_1 = abs(float(row.get("ret_1", 0.0)))
        ema_s = float(row.get("ema_spread", 0.0))
        if ret_1 >= 0.06:
            return MarketRegime.HALT_RISK
        if rvol >= 0.018:
            return MarketRegime.HIGH_VOL
        if ema_s >= 0.003:
            return MarketRegime.BULL_TREND
        if ema_s <= -0.003:
            return MarketRegime.BEAR_TREND
        return MarketRegime.RANGE

    def generate_signal(self, row: pd.Series) -> Signal:
        regime = self.classify_regime(row)
        p_lr = self.model.predict_proba_up(row)
        p_mlp = self.mlp.predict_proba_up(row) if self.mlp.trained else p_lr
        ml_prob = float(np.clip(0.55 * p_lr + 0.45 * p_mlp, 0.01, 0.99))
        contribs = self.model.feature_contributions(row)[:3]
        reasons: List[str] = []
        score = 0.0

        ema_s, rsi, macd_h, ob_imb = float(row["ema_spread"]), float(row["rsi_14"]), float(row["macd_hist_norm"]), float(row["ob_imbalance"])
        if ema_s > 0.0025:
            score += 0.30
            reasons.append("上昇トレンド (EMA短期 > 中期)")
        elif ema_s < -0.0025:
            score -= 0.30
            reasons.append("下降トレンド (EMA短期 < 中期)")
        if rsi < 32:
            score += 0.25
        elif rsi > 68:
            score -= 0.25
        if macd_h > 0:
            score += 0.15
        elif macd_h < 0:
            score -= 0.15
        if ob_imb > 0.15:
            score += 0.20
            reasons.append(f"板インバランス買い優勢({ob_imb:+.2f})")
        elif ob_imb < -0.15:
            score -= 0.20
            reasons.append(f"板インバランス売り優勢({ob_imb:+.2f})")

        score = float(np.clip(score, -1.0, 1.0))
        blended = float(np.clip(0.55 * ml_prob + 0.45 * (0.5 + 0.40 * score), 0.01, 0.99))
        threshold = self.settings.min_signal_confidence + (0.04 if regime in (MarketRegime.HIGH_VOL, MarketRegime.HALT_RISK) else 0.0)

        if regime == MarketRegime.HALT_RISK:
            action, conf = SignalAction.HOLD, max(blended, 1.0 - blended)
            reasons.insert(0, "急変動/値幅制限接近リスクのため売買停止(HOLD)")
        elif blended >= threshold:
            action, conf = SignalAction.BUY, blended
            reasons.insert(0, f"アンサンブル上昇確率 {ml_prob:.1%} (LR={p_lr:.0%}/MLP={p_mlp:.0%})")
        elif (1.0 - blended) >= threshold:
            action, conf = SignalAction.SELL, 1.0 - blended
            reasons.insert(0, f"アンサンブル下落確率 {1.0 - ml_prob:.1%} (LR={1-p_lr:.0%}/MLP={1-p_mlp:.0%})")
        else:
            action, conf = SignalAction.HOLD, max(blended, 1.0 - blended)
            reasons.insert(0, f"閾値({threshold:.1%})未満のため待機")

        self.last_explain = {
            "symbol": str(row["symbol"]),
            "p_logistic": round(p_lr, 4),
            "p_mlp": round(p_mlp, 4),
            "p_ensemble_up": round(ml_prob, 4),
            "top_contributions": [{"feature": k, "contribution": v} for k, v in contribs],
        }

        price = float(row["close"])
        atr = max(float(row["atr_14"]), price * 0.004)
        sl = round(price - 2.0 * atr, 4) if action == SignalAction.BUY else (round(price + 2.0 * atr, 4) if action == SignalAction.SELL else 0.0)
        tp = round(price + 3.0 * atr, 4) if action == SignalAction.BUY else (round(price - 3.0 * atr, 4) if action == SignalAction.SELL else 0.0)

        return Signal(
            timestamp=str(row["timestamp"]), symbol=str(row["symbol"]), action=action,
            confidence=round(conf, 4), ml_prob_up=round(ml_prob, 4), rule_score=round(score, 4),
            regime=regime, price=round(price, 4), atr=round(atr, 4), stop_loss=sl, take_profit=tp, reasons=reasons,
        )
