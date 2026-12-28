"""AIシグナル予測エンジン。純NumPy実装のL2正則化ロジスティック回帰＋レジーム適応型アンサンブル。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .config import Settings
from .features import FEATURE_COLUMNS
from .models import MarketRegime, Signal, SignalAction


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class LogisticSignalModel:
    """外部MLライブラリ不要で学習・保存・推論が可能なL2正則化ロジスティック回帰。"""

    def __init__(self, feature_names: List[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        n = len(self.feature_names)
        self.weights = np.zeros(n, dtype=float)
        self.bias = 0.0
        self.mean = np.zeros(n, dtype=float)
        self.std = np.ones(n, dtype=float)
        self.trained = False
        self.train_accuracy = 0.0

    def fit(
        self,
        df_features: pd.DataFrame,
        learning_rate: float = 0.05,
        epochs: int = 350,
        l2_reg: float = 0.02,
    ) -> Dict[str, float]:
        if len(df_features) < 40:
            raise ValueError("学習には最低40行以上の特徴量データが必要です。")
        X = df_features[self.feature_names].astype(float).to_numpy()
        y = df_features["target_up"].astype(float).to_numpy()

        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std

        n_samples, n_features = Xs.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0

        for _ in range(epochs):
            logits = Xs @ self.weights + self.bias
            preds = _sigmoid(logits)
            error = preds - y
            grad_w = (Xs.T @ error) / n_samples + l2_reg * self.weights
            grad_b = float(error.mean())
            self.weights -= learning_rate * grad_w
            self.bias -= learning_rate * grad_b

        probs = _sigmoid(Xs @ self.weights + self.bias)
        self.train_accuracy = float(((probs >= 0.5).astype(float) == y).mean())
        eps = 1e-12
        loss = float(-np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps)))
        self.trained = True
        return {"train_accuracy": self.train_accuracy, "train_log_loss": loss, "samples": float(n_samples)}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[col]) for col in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        return float(_sigmoid(float(xs @ self.weights + self.bias)))

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "trained": self.trained,
            "train_accuracy": self.train_accuracy,
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "LogisticSignalModel":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(feature_names=data["feature_names"])
        model.weights = np.array(data["weights"], dtype=float)
        model.bias = float(data["bias"])
        model.mean = np.array(data["mean"], dtype=float)
        model.std = np.array(data["std"], dtype=float)
        model.trained = bool(data["trained"])
        model.train_accuracy = float(data.get("train_accuracy", 0.0))
        return model


class AIEngine:
    """レジーム判定＋ML確率＋テクニカル根拠を組み合わせるシグナル生成エンジン。"""

    def __init__(self, settings: Settings, model: LogisticSignalModel | None = None) -> None:
        self.settings = settings
        self.model = model or LogisticSignalModel(FEATURE_COLUMNS)

    def train(self, df_features: pd.DataFrame) -> Dict[str, float]:
        # 最終行は target_up が翌足未確定のため除外
        train_df = df_features.iloc[:-1].copy()
        return self.model.fit(
            train_df,
            learning_rate=self.settings.ml_learning_rate,
            epochs=self.settings.ml_epochs,
            l2_reg=self.settings.ml_l2_reg,
        )

    def classify_regime(self, row: pd.Series) -> MarketRegime:
        rvol = float(row.get("realized_vol_24", 0.008))
        ema_spread = float(row.get("ema_spread", 0.0))
        if rvol >= 0.022:
            return MarketRegime.HIGH_VOLATILITY
        if ema_spread >= 0.004:
            return MarketRegime.TRENDING_UP
        if ema_spread <= -0.004:
            return MarketRegime.TRENDING_DOWN
        return MarketRegime.RANGE_BOUND

    def generate_signal(self, row: pd.Series) -> Signal:
        regime = self.classify_regime(row)
        ml_prob = self.model.predict_proba_up(row)
        reasons: List[str] = []

        # ルールスコア（-1.0〜+1.0）
        score = 0.0
        ema_spread = float(row["ema_spread"])
        rsi = float(row["rsi_14"])
        macd_h = float(row["macd_hist_norm"])
        ob_imb = float(row["ob_imbalance"])
        bb_pos = float(row["bb_pos"])

        if ema_spread > 0.003:
            score += 0.30
            reasons.append("EMA短期が中期を上回り上昇トレンド")
        elif ema_spread < -0.003:
            score -= 0.30
            reasons.append("EMA短期が中期を下回り下降トレンド")

        if rsi < 32.0:
            score += 0.25
            reasons.append(f"RSI({rsi:.1f})が売られすぎ水準")
        elif rsi > 68.0:
            score -= 0.25
            reasons.append(f"RSI({rsi:.1f})が買われすぎ水準")

        if macd_h > 0:
            score += 0.15
            reasons.append("MACDヒストグラムがプラス圏")
        elif macd_h < 0:
            score -= 0.15
            reasons.append("MACDヒストグラムがマイナス圏")

        if ob_imb > 0.18:
            score += 0.20
            reasons.append(f"板インバランス買い優勢({ob_imb:+.2f})")
        elif ob_imb < -0.18:
            score -= 0.20
            reasons.append(f"板インバランス売り優勢({ob_imb:+.2f})")

        if bb_pos < -0.85 and regime == MarketRegime.RANGE_BOUND:
            score += 0.15
            reasons.append("レンジ相場でボリンジャー下限付近")
        elif bb_pos > 0.85 and regime == MarketRegime.RANGE_BOUND:
            score -= 0.15
            reasons.append("レンジ相場でボリンジャー上限付近")

        score = float(np.clip(score, -1.0, 1.0))

        # ML確率（0..1）とルール確率（0..1）のアンサンブル
        rule_prob = 0.5 + 0.40 * score
        blended_prob_up = float(np.clip(0.55 * ml_prob + 0.45 * rule_prob, 0.01, 0.99))

        # 高ボラ時は閾値を厳格化してダマシを抑制
        min_conf = self.settings.min_signal_confidence + (0.04 if regime == MarketRegime.HIGH_VOLATILITY else 0.0)

        if blended_prob_up >= min_conf:
            action = SignalAction.BUY
            confidence = blended_prob_up
            reasons.insert(0, f"ML上昇確率 {ml_prob:.1%} / 総合スコア {blended_prob_up:.1%}")
        elif (1.0 - blended_prob_up) >= min_conf:
            action = SignalAction.SELL
            confidence = 1.0 - blended_prob_up
            reasons.insert(0, f"ML下落確率 {1.0 - ml_prob:.1%} / 総合売り信頼度 {confidence:.1%}")
        else:
            action = SignalAction.HOLD
            confidence = max(blended_prob_up, 1.0 - blended_prob_up)
            reasons.insert(0, f"閾値({min_conf:.1%})未満のため待機")

        price = float(row["close"])
        atr = max(float(row["atr_14"]), price * 0.005)
        if action == SignalAction.BUY:
            stop_loss = round(price - self.settings.atr_stop_multiplier * atr, 4)
            take_profit = round(price + self.settings.atr_take_profit_multiplier * atr, 4)
        elif action == SignalAction.SELL:
            stop_loss = round(price + self.settings.atr_stop_multiplier * atr, 4)
            take_profit = round(price - self.settings.atr_take_profit_multiplier * atr, 4)
        else:
            stop_loss = 0.0
            take_profit = 0.0

        return Signal(
            timestamp=str(row["timestamp"]),
            symbol=str(row["symbol"]),
            action=action,
            confidence=round(confidence, 4),
            ml_prob_up=round(ml_prob, 4),
            rule_score=round(score, 4),
            regime=regime,
            price=round(price, 4),
            atr=round(atr, 4),
            stop_loss=stop_loss,
            take_profit=take_profit,
            reasons=reasons,
        )
