"""AIシグナル予測エンジン v2.0。

純NumPy実装の3モデルアンサンブル（L2ロジスティック回帰 + 1隠れ層MLP + ガウシアンNB）、
市場レジーム分類、特徴量寄与度（SHAP近似）による判断根拠説明、JSON永続化を提供します。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import Settings
from .features import FEATURE_COLUMNS
from .models import MarketRegime, Signal, SignalAction


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


class LogisticSignalModel:
    """L2正則化ロジスティック回帰（特徴量寄与度の説明性を保持）。"""

    def __init__(self, feature_names: List[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        n = len(self.feature_names)
        self.weights = np.zeros(n, dtype=float)
        self.bias = 0.0
        self.mean = np.zeros(n, dtype=float)
        self.std = np.ones(n, dtype=float)
        self.trained = False
        self.train_accuracy = 0.0

    def fit(self, df_features: pd.DataFrame, lr: float = 0.05, epochs: int = 350, l2_reg: float = 0.02) -> Dict[str, float]:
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
            preds = _sigmoid(Xs @ self.weights + self.bias)
            err = preds - y
            self.weights -= lr * ((Xs.T @ err) / n_samples + l2_reg * self.weights)
            self.bias -= lr * float(err.mean())

        probs = _sigmoid(Xs @ self.weights + self.bias)
        self.train_accuracy = float(((probs >= 0.5).astype(float) == y).mean())
        eps = 1e-12
        brier = float(np.mean((probs - y) ** 2))
        loss = float(-np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps)))
        self.trained = True
        return {"train_accuracy": self.train_accuracy, "train_log_loss": loss, "brier_score": brier}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[col]) for col in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        return float(_sigmoid(float(xs @ self.weights + self.bias)))

    def feature_contributions(self, row: pd.Series | Dict[str, Any]) -> List[Tuple[str, float]]:
        """線形ロジット寄与度（SHAP近似）を大きい順に返します。"""
        if not self.trained:
            return []
        x = np.array([float(row[col]) for col in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        contribs = xs * self.weights
        pairs = [(self.feature_names[i], round(float(contribs[i]), 4)) for i in range(len(self.feature_names))]
        pairs.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return pairs

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "trained": self.trained,
            "train_accuracy": self.train_accuracy,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LogisticSignalModel":
        m = cls(feature_names=data["feature_names"])
        m.weights = np.array(data["weights"], dtype=float)
        m.bias = float(data["bias"])
        m.mean = np.array(data["mean"], dtype=float)
        m.std = np.array(data["std"], dtype=float)
        m.trained = bool(data["trained"])
        m.train_accuracy = float(data.get("train_accuracy", 0.0))
        return m

    def save(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "LogisticSignalModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class MLPSignalModel:
    """純NumPy実装の1隠れ層MLPニューラルネットワーク（tanh活性＋L2正則化）。"""

    def __init__(self, feature_names: List[str] | None = None, hidden_size: int = 12, seed: int = 42) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        self.hidden_size = hidden_size
        self.seed = seed
        n_in = len(self.feature_names)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / max(n_in, 1)), size=(n_in, hidden_size))
        self.b1 = np.zeros(hidden_size, dtype=float)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / max(hidden_size, 1)), size=(hidden_size,))
        self.b2 = 0.0
        self.mean = np.zeros(n_in, dtype=float)
        self.std = np.ones(n_in, dtype=float)
        self.trained = False
        self.train_accuracy = 0.0

    def fit(self, df_features: pd.DataFrame, lr: float = 0.03, epochs: int = 240, l2_reg: float = 0.015) -> Dict[str, float]:
        if len(df_features) < 40:
            raise ValueError("学習には最低40行以上必要です。")
        X = df_features[self.feature_names].astype(float).to_numpy()
        y = df_features["target_up"].astype(float).to_numpy()
        self.mean = X.mean(axis=0)
        self.std = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
        Xs = (X - self.mean) / self.std

        n = len(Xs)
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / Xs.shape[1]), size=(Xs.shape[1], self.hidden_size))
        self.b1 = np.zeros(self.hidden_size, dtype=float)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_size), size=(self.hidden_size,))
        self.b2 = 0.0

        for _ in range(epochs):
            z1 = Xs @ self.W1 + self.b1
            a1 = np.tanh(z1)
            probs = _sigmoid(a1 @ self.W2 + self.b2)
            err = probs - y

            dW2 = (a1.T @ err) / n + l2_reg * self.W2
            db2 = float(err.mean())
            da1 = np.outer(err, self.W2) * (1.0 - a1 ** 2)
            dW1 = (Xs.T @ da1) / n + l2_reg * self.W1
            db1 = da1.mean(axis=0)

            self.W2 -= lr * dW2
            self.b2 -= lr * db2
            self.W1 -= lr * dW1
            self.b1 -= lr * db1

        probs_f = _sigmoid(np.tanh(Xs @ self.W1 + self.b1) @ self.W2 + self.b2)
        self.train_accuracy = float(((probs_f >= 0.5).astype(float) == y).mean())
        self.trained = True
        return {"mlp_train_accuracy": self.train_accuracy}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        xs = (x - self.mean) / self.std
        a1 = np.tanh(xs @ self.W1 + self.b1)
        return float(_sigmoid(float(a1 @ self.W2 + self.b2)))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "hidden_size": self.hidden_size,
            "W1": self.W1.tolist(),
            "b1": self.b1.tolist(),
            "W2": self.W2.tolist(),
            "b2": self.b2,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "trained": self.trained,
            "train_accuracy": self.train_accuracy,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MLPSignalModel":
        m = cls(data["feature_names"], hidden_size=int(data["hidden_size"]))
        m.W1 = np.array(data["W1"], dtype=float)
        m.b1 = np.array(data["b1"], dtype=float)
        m.W2 = np.array(data["W2"], dtype=float)
        m.b2 = float(data["b2"])
        m.mean = np.array(data["mean"], dtype=float)
        m.std = np.array(data["std"], dtype=float)
        m.trained = bool(data["trained"])
        m.train_accuracy = float(data.get("train_accuracy", 0.0))
        return m


class GaussianNBModel:
    """軽量ガウシアン・ナイーブベイズ分類器（生成モデル多様性用）。"""

    def __init__(self, feature_names: List[str] | None = None) -> None:
        self.feature_names = list(feature_names or FEATURE_COLUMNS)
        n = len(self.feature_names)
        self.mu_0 = np.zeros(n)
        self.var_0 = np.ones(n)
        self.mu_1 = np.zeros(n)
        self.var_1 = np.ones(n)
        self.prior_1 = 0.5
        self.trained = False

    def fit(self, df_features: pd.DataFrame) -> Dict[str, float]:
        X = df_features[self.feature_names].astype(float).to_numpy()
        y = df_features["target_up"].astype(float).to_numpy()
        X0, X1 = X[y == 0], X[y == 1]
        if len(X0) < 5 or len(X1) < 5:
            self.trained = False
            return {"nb_train_accuracy": 0.5}
        self.mu_0 = X0.mean(axis=0)
        self.var_0 = np.maximum(X0.var(axis=0), 1e-4)
        self.mu_1 = X1.mean(axis=0)
        self.var_1 = np.maximum(X1.var(axis=0), 1e-4)
        self.prior_1 = float(np.clip(len(X1) / len(X), 0.1, 0.9))
        self.trained = True
        preds = np.array([self.predict_proba_up({c: X[i, j] for j, c in enumerate(self.feature_names)}) for i in range(len(X))])
        return {"nb_train_accuracy": float(((preds >= 0.5).astype(float) == y).mean())}

    def predict_proba_up(self, row: pd.Series | Dict[str, Any]) -> float:
        if not self.trained:
            return 0.5
        x = np.array([float(row[c]) for c in self.feature_names], dtype=float)
        ll0 = -0.5 * np.sum(np.log(2 * np.pi * self.var_0) + ((x - self.mu_0) ** 2) / self.var_0) + np.log(1.0 - self.prior_1)
        ll1 = -0.5 * np.sum(np.log(2 * np.pi * self.var_1) + ((x - self.mu_1) ** 2) / self.var_1) + np.log(self.prior_1)
        return float(_sigmoid(float(np.clip(ll1 - ll0, -20.0, 20.0))))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "mu_0": self.mu_0.tolist(),
            "var_0": self.var_0.tolist(),
            "mu_1": self.mu_1.tolist(),
            "var_1": self.var_1.tolist(),
            "prior_1": self.prior_1,
            "trained": self.trained,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GaussianNBModel":
        m = cls(data["feature_names"])
        m.mu_0 = np.array(data["mu_0"], dtype=float)
        m.var_0 = np.array(data["var_0"], dtype=float)
        m.mu_1 = np.array(data["mu_1"], dtype=float)
        m.var_1 = np.array(data["var_1"], dtype=float)
        m.prior_1 = float(data["prior_1"])
        m.trained = bool(data["trained"])
        return m


class AIEngine:
    """v2.0 3モデルアンサンブル + レジーム適応 + 特徴量寄与度説明エンジン。"""

    def __init__(self, settings: Settings, model: LogisticSignalModel | None = None) -> None:
        self.settings = settings
        self.model = model or LogisticSignalModel(FEATURE_COLUMNS)
        self.mlp = MLPSignalModel(FEATURE_COLUMNS, hidden_size=12, seed=42)
        self.nb = GaussianNBModel(FEATURE_COLUMNS)
        self.last_model_breakdown: Dict[str, Any] = {}

    def train(self, df_features: pd.DataFrame) -> Dict[str, float]:
        train_df = df_features.iloc[:-1].copy()
        m_lr = self.model.fit(train_df, lr=self.settings.ml_learning_rate, epochs=self.settings.ml_epochs, l2_reg=self.settings.ml_l2_reg)
        m_mlp = self.mlp.fit(train_df, lr=0.03, epochs=220, l2_reg=0.02)
        m_nb = self.nb.fit(train_df)
        return {**m_lr, **m_mlp, **m_nb, "samples": float(len(train_df))}

    def save_ensemble(self, path: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "2.0.0",
            "logistic": self.model.to_dict(),
            "mlp": self.mlp.to_dict(),
            "naive_bayes": self.nb.to_dict(),
        }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def load_ensemble(self, path: str) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "logistic" in data:
            self.model = LogisticSignalModel.from_dict(data["logistic"])
            self.mlp = MLPSignalModel.from_dict(data["mlp"])
            self.nb = GaussianNBModel.from_dict(data["naive_bayes"])
        else:
            self.model = LogisticSignalModel.from_dict(data)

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
        p_lr = self.model.predict_proba_up(row)
        p_mlp = self.mlp.predict_proba_up(row) if self.mlp.trained else p_lr
        p_nb = self.nb.predict_proba_up(row) if self.nb.trained else p_lr
        ml_prob = float(np.clip(0.45 * p_lr + 0.35 * p_mlp + 0.20 * p_nb, 0.01, 0.99))

        contribs = self.model.feature_contributions(row)[:3]
        reasons: List[str] = []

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
        elif macd_h < 0:
            score -= 0.15

        if ob_imb > 0.18:
            score += 0.20
            reasons.append(f"板インバランス買い優勢({ob_imb:+.2f})")
        elif ob_imb < -0.18:
            score -= 0.20
            reasons.append(f"板インバランス売り優勢({ob_imb:+.2f})")

        if bb_pos < -0.85 and regime == MarketRegime.RANGE_BOUND:
            score += 0.15
        elif bb_pos > 0.85 and regime == MarketRegime.RANGE_BOUND:
            score -= 0.15

        score = float(np.clip(score, -1.0, 1.0))
        rule_prob = 0.5 + 0.40 * score
        blended = float(np.clip(0.55 * ml_prob + 0.45 * rule_prob, 0.01, 0.99))
        min_conf = self.settings.min_signal_confidence + (0.04 if regime == MarketRegime.HIGH_VOLATILITY else 0.0)

        if blended >= min_conf:
            action, confidence = SignalAction.BUY, blended
            reasons.insert(0, f"アンサンブル上昇確率 {ml_prob:.1%} (LR={p_lr:.0%}/MLP={p_mlp:.0%}/NB={p_nb:.0%})")
        elif (1.0 - blended) >= min_conf:
            action, confidence = SignalAction.SELL, 1.0 - blended
            reasons.insert(0, f"アンサンブル下落確率 {1.0 - ml_prob:.1%} (LR={1-p_lr:.0%}/MLP={1-p_mlp:.0%}/NB={1-p_nb:.0%})")
        else:
            action, confidence = SignalAction.HOLD, max(blended, 1.0 - blended)
            reasons.insert(0, f"閾値({min_conf:.1%})未満のため待機")

        if contribs:
            drv = ", ".join(f"{k}:{v:+.3f}" for k, v in contribs)
            reasons.append(f"主要寄与特徴量: {drv}")

        self.last_model_breakdown = {
            "symbol": str(row["symbol"]),
            "p_logistic": round(p_lr, 4),
            "p_mlp": round(p_mlp, 4),
            "p_naive_bayes": round(p_nb, 4),
            "p_ensemble_up": round(ml_prob, 4),
            "rule_score": round(score, 4),
            "blended_prob_up": round(blended, 4),
            "top_contributions": [{"feature": k, "contribution": v} for k, v in contribs],
        }

        price = float(row["close"])
        atr = max(float(row["atr_14"]), price * 0.005)
        if action == SignalAction.BUY:
            sl = round(price - self.settings.atr_stop_multiplier * atr, 4)
            tp = round(price + self.settings.atr_take_profit_multiplier * atr, 4)
        elif action == SignalAction.SELL:
            sl = round(price + self.settings.atr_stop_multiplier * atr, 4)
            tp = round(price - self.settings.atr_take_profit_multiplier * atr, 4)
        else:
            sl, tp = 0.0, 0.0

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
            stop_loss=sl,
            take_profit=tp,
            reasons=reasons,
        )
