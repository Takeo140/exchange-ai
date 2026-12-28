"""イベント駆動バックテストエンジン＆パフォーマンス評価指標。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .ai_engine import AIEngine
from .anomaly_detector import AnomalyDetector
from .config import Settings
from .execution import PaperBroker
from .features import compute_features
from .models import Side, SignalAction
from .risk_manager import RiskManager


@dataclass
class BacktestSummary:
    symbol: str
    bars_total: int
    bars_tested: int
    initial_cash: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    trades_closed: int
    win_rate_pct: float
    profit_factor: float
    total_fees_paid: float
    anomalies_detected: int
    kill_switch_triggered: bool
    train_accuracy: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_backtest(
    df_raw: pd.DataFrame,
    settings: Settings,
    train_ratio: float = 0.45,
    periods_per_year: int = 8760,
    export_dir: str | None = None,
) -> tuple[BacktestSummary, pd.DataFrame, List[Dict[str, object]]]:
    """学習区間と検証区間を厳密に分離してバックテストを実行します。"""
    symbol = str(df_raw["symbol"].iloc[0])
    df_feat = compute_features(df_raw)
    split_idx = max(80, int(len(df_feat) * train_ratio))
    split_idx = min(split_idx, len(df_feat) - 30)

    train_df = df_feat.iloc[:split_idx].copy()
    test_df = df_feat.iloc[split_idx:].copy().reset_index(drop=True)

    ai = AIEngine(settings)
    train_metrics = ai.train(train_df)
    detector = AnomalyDetector(settings)
    broker = PaperBroker(settings)
    risk = RiskManager(settings)

    equity_records: List[Dict[str, object]] = []
    anomalies_log: List[Dict[str, object]] = []

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        ts = str(row["timestamp"])
        price = float(row["close"])
        mark_prices = {symbol: price}
        pos = broker.get_position(symbol)

        # 24バーごとに日次損失基準を更新
        if i > 0 and i % 24 == 0:
            risk.reset_daily(broker.total_equity(mark_prices))

        # 異常検知
        alerts = detector.inspect_bar(row)
        for alert in alerts:
            anomalies_log.append(alert.to_dict())

        # ストップロス / テイクプロフィット判定
        if pos.quantity > 0:
            if pos.stop_loss > 0 and price <= pos.stop_loss:
                broker.execute_market_order(ts, symbol, Side.SELL, pos.quantity, price, reason="STOP_LOSS")
            elif pos.take_profit > 0 and price >= pos.take_profit:
                broker.execute_market_order(ts, symbol, Side.SELL, pos.quantity, price, reason="TAKE_PROFIT")

        # ポートフォリオ状態更新とサーキットブレーカー
        eq = broker.total_equity(mark_prices)
        exp_notional = broker.total_exposure_notional(mark_prices)
        risk.update_equity(eq, exp_notional)

        # AIシグナル生成（重大な異常検知中は新規買いをブロック）
        has_critical_anomaly = any(a.severity.value == "CRITICAL" for a in alerts)
        signal = ai.generate_signal(row)

        if signal.action == SignalAction.BUY and pos.quantity == 0 and not has_critical_anomaly:
            qty = risk.calculate_order_quantity(signal, eq, broker.cash, exp_notional)
            ok, _ = risk.validate_order(symbol, Side.BUY, qty, price, eq, pos.quantity)
            if ok and qty > 0:
                broker.execute_market_order(
                    ts,
                    symbol,
                    Side.BUY,
                    qty,
                    price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    reason=f"AI_BUY(conf={signal.confidence:.2f})",
                )
        elif signal.action == SignalAction.SELL and pos.quantity > 0:
            broker.execute_market_order(
                ts,
                symbol,
                Side.SELL,
                pos.quantity,
                price,
                reason=f"AI_SELL(conf={signal.confidence:.2f})",
            )

        eq_after = broker.total_equity(mark_prices)
        equity_records.append(
            {
                "timestamp": ts,
                "close": price,
                "equity": round(eq_after, 2),
                "cash": round(broker.cash, 2),
                "position_qty": round(broker.get_position(symbol).quantity, 6),
                "signal": signal.action.value,
                "confidence": signal.confidence,
            }
        )

    eq_df = pd.DataFrame(equity_records)
    returns = eq_df["equity"].pct_change().fillna(0.0).to_numpy()
    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns))
    downside = returns[returns < 0]
    down_std = float(np.std(downside)) if len(downside) > 0 else 0.0

    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0
    sortino = (mean_r / down_std * math.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0

    running_max = eq_df["equity"].cummax()
    dd_series = (running_max - eq_df["equity"]) / running_max.replace(0, np.nan)
    max_dd_pct = float(dd_series.fillna(0.0).max() * 100.0)

    final_eq = float(eq_df["equity"].iloc[-1])
    total_ret_pct = (final_eq / settings.initial_cash - 1.0) * 100.0

    pnls = broker.closed_trade_pnls
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 1e-9 else (gross_profit if gross_profit > 0 else 0.0)

    summary = BacktestSummary(
        symbol=symbol,
        bars_total=len(df_feat),
        bars_tested=len(test_df),
        initial_cash=settings.initial_cash,
        final_equity=round(final_eq, 2),
        total_return_pct=round(total_ret_pct, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        trades_closed=len(pnls),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 3),
        total_fees_paid=round(broker.total_fees_paid, 2),
        anomalies_detected=len(anomalies_log),
        kill_switch_triggered=risk.status.kill_switch_active,
        train_accuracy=round(train_metrics["train_accuracy"] * 100.0, 2),
    )

    if export_dir:
        out_path = Path(export_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        safe_sym = symbol.replace("/", "_")
        eq_df.to_csv(out_path / f"equity_{safe_sym}.csv", index=False)
        (out_path / f"summary_{safe_sym}.json").write_text(
            json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_path / f"anomalies_{safe_sym}.json").write_text(
            json.dumps(anomalies_log, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return summary, eq_df, anomalies_log
