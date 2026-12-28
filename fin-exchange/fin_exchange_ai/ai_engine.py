"""金融取引所向けAIエンジン：シグナル予測・レジーム判定・最適執行(TWAP/インパクト推計)。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import Settings
from .features import FEATURE_COLUMNS
from .models import MarketRegime, Signal, SignalAction


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class LogisticAlphaModel:
    """純NumPy実装のL2正則化ロジスティック回帰アルファモデル。"""

    def __init__(self, feature_names: List[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        n = len(self.feature_names)
        self.weights = np.zeros(n, dtype=float)
        self.bias = 0.0
        self.mean = np.zeros(n, dtype=float)
        self.std = np.ones(n, dtype=float)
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
        self.weights = np.zeros(Xs.shape[1], dtype=float)
        self.bias = 0.0

        for _ in range(epochs):
            probs = _sigmoid(Xs @ self.weights + self.bias)
            err = probs - y
            self.weights -= lr * ((Xs.T @ err) / n + l2 * self.weights)
            self.bias -= lr * float(err.mean())

        preds = _sigmoid(Xs @ self.weights + self.bias)
        self.train_accuracy = float(((preds >= 0.5).astype(float) == y).mean())
        self.trained = True
        return {"train_accuracy": self.train_accuracy, "samples": float(n)}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        return float(_sigmoid(float(xs @ self.weights + self.bias)))

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(
                {
                    "feature_names": self.feature_names,
                    "weights": self.weights.tolist(),
                    "bias": self.bias,
                    "mean": self.mean.tolist(),
                    "std": self.std.tolist(),
                    "trained": self.trained,
                    "train_accuracy": self.train_accuracy,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "LogisticAlphaModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        m = cls(d["feature_names"])
        m.weights = np.array(d["weights"], dtype=float)
        m.bias = float(d["bias"])
        m.mean = np.array(d["mean"], dtype=float)
        m.std = np.array(d["std"], dtype=float)
        m.trained = bool(d["trained"])
        m.train_accuracy = float(d.get("train_accuracy", 0.0))
        return m


class ExecutionPlanner:
    """Almgren-Chriss 近似の市場インパクト推計とTWAP最適執行スケジュール生成。"""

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
        # 一時的市場インパクト（bps）= 簡易平方根法則
        est_impact_bps = round(12.0 * volatility * 100.0 * math.sqrt(max(participation, 1e-6)), 2)
        schedule = [
            {
                "slice_no": idx + 1,
                "offset_min": round(idx * interval, 1),
                "quantity": round(slice_qty, 4),
            }
            for idx in range(slices)
        ]
        return {
            "symbol": symbol,
            "side": side,
            "algo": "TWAP",
            "total_quantity": total_quantity,
            "duration_minutes": duration_minutes,
            "estimated_impact_bps": est_impact_bps,
            "participation_rate_pct": round(participation * 100.0, 3),
            "schedule": schedule,
        }


class ExchangeAIEngine:
    def __init__(self, settings: Settings, model: LogisticAlphaModel | None = None) -> None:
        self.settings = settings
        self.model = model or LogisticAlphaModel(FEATURE_COLUMNS)

    def train(self, df_feat: pd.DataFrame) -> Dict[str, float]:
        return self.model.fit(
            df_feat.iloc[:-1],
            lr=self.settings.ml_learning_rate,
            epochs=self.settings.ml_epochs,
            l2=self.settings.ml_l2_reg,
        )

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
        ml_prob = self.model.predict_proba_up(row)
        reasons: List[str] = []
        score = 0.0

        ema_s = float(row["ema_spread"])
        rsi = float(row["rsi_14"])
        macd_h = float(row["macd_hist_norm"])
        ob_imb = float(row["ob_imbalance"])

        if ema_s > 0.0025:
            score += 0.30
            reasons.append("上昇トレンド (EMA短期 > 中期)")
        elif ema_s < -0.0025:
            score -= 0.30
            reasons.append("下降トレンド (EMA短期 < 中期)")

        if rsi < 32:
            score += 0.25
            reasons.append(f"RSI({rsi:.1f}) 売られすぎ")
        elif rsi > 68:
            score -= 0.25
            reasons.append(f"RSI({rsi:.1f}) 買われすぎ")

        if macd_h > 0:
            score += 0.15
            reasons.append("MACDヒストグラム陽転")
        elif macd_h < 0:
            score -= 0.15
            reasons.append("MACDヒストグラム陰転")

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
            reasons.insert(0, f"ML上昇確率 {ml_prob:.1%} / 総合買い信頼度 {conf:.1%}")
        elif (1.0 - blended) >= threshold:
            action, conf = SignalAction.SELL, 1.0 - blended
            reasons.insert(0, f"ML下落確率 {1.0 - ml_prob:.1%} / 総合売り信頼度 {conf:.1%}")
        else:
            action, conf = SignalAction.HOLD, max(blended, 1.0 - blended)
            reasons.insert(0, f"閾値({threshold:.1%})未満のため待機")

        price = float(row["close"])
        atr = max(float(row["atr_14"]), price * 0.004)
        sl = round(price - 2.0 * atr, 4) if action == SignalAction.BUY else (round(price + 2.0 * atr, 4) if action == SignalAction.SELL else 0.0)
        tp = round(price + 3.0 * atr, 4) if action == SignalAction.BUY else (round(price - 3.0 * atr, 4) if action == SignalAction.SELL else 0.0)

        return Signal(
            timestamp=str(row["timestamp"]),
            symbol=str(row["symbol"]),
            action=action,
            confidence=round(conf, 4),
            ml_prob_up=round(ml_prob, 4),
            rule_score=round(score, 4),
            regime=regime,
            price=round(price, 4),
            atr=round(atr, 4),
            stop_loss=sl,
            take_profit=tp,
            reasons=reasons,
        )
