"""ウォークフォワード対応バックテスト＆モンテカルロ・ストレステスト v2.0。"""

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
    benchmark_return_pct: float
    alpha_vs_bh_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    var_95_pct: float
    cvar_95_pct: float
    trades_closed: int
    win_rate_pct: float
    profit_factor: float
    total_fees_paid: float
    anomalies_detected: int
    kill_switch_triggered: bool
    train_accuracy: float
    walk_forward_retrains: int

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_monte_carlo_stress(returns: np.ndarray, initial_cash: float = 100_000.0, sims: int = 300, seed: int = 42) -> Dict[str, float]:
    """リターン系列のブートストラップ再抽出によるストレステスト。"""
    if len(returns) < 20:
        return {"p05_final_equity": initial_cash, "p50_final_equity": initial_cash, "p95_final_equity": initial_cash, "worst_drawdown_pct": 0.0}
    rng = np.random.default_rng(seed)
    n = len(returns)
    finals = np.zeros(sims)
    worst_dd = 0.0
    for s in range(sims):
        sample = rng.choice(returns, size=n, replace=True)
        path = initial_cash * np.cumprod(1.0 + sample)
        finals[s] = path[-1]
        peaks = np.maximum.accumulate(path)
        dd = float(np.max((peaks - path) / np.maximum(peaks, 1.0)))
        if dd > worst_dd:
            worst_dd = dd
    return {
        "simulations": float(sims),
        "p05_final_equity": round(float(np.percentile(finals, 5)), 2),
        "p50_final_equity": round(float(np.percentile(finals, 50)), 2),
        "p95_final_equity": round(float(np.percentile(finals, 95)), 2),
        "worst_drawdown_pct": round(worst_dd * 100.0, 2),
    }


def run_backtest(
    df_raw: pd.DataFrame,
    settings: Settings,
    train_ratio: float = 0.45,
    periods_per_year: int = 8760,
    retrain_every_bars: int = 120,
    export_dir: str | None = None,
) -> tuple[BacktestSummary, pd.DataFrame, List[Dict[str, object]]]:
    symbol = str(df_raw["symbol"].iloc[0])
    df_feat = compute_features(df_raw)
    split_idx = max(80, min(int(len(df_feat) * train_ratio), len(df_feat) - 30))

    train_df = df_feat.iloc[:split_idx].copy()
    test_df = df_feat.iloc[split_idx:].copy().reset_index(drop=True)

    ai = AIEngine(settings)
    train_metrics = ai.train(train_df)
    retrains = 0
    detector = AnomalyDetector(settings)
    broker = PaperBroker(settings)
    risk = RiskManager(settings)

    equity_records: List[Dict[str, object]] = []
    anomalies_log: List[Dict[str, object]] = []
    ret_hist: List[float] = []

    first_price = float(test_df.iloc[0]["close"])
    last_price = float(test_df.iloc[-1]["close"])
    bh_ret_pct = (last_price / max(first_price, 1e-8) - 1.0) * 100.0

    for i in range(len(test_df)):
        # ウォークフォワード再学習（未来リークなし）
        if retrain_every_bars > 0 and i > 0 and i % retrain_every_bars == 0:
            hist_end = split_idx + i
            hist_start = max(0, hist_end - 300)
            ai.train(df_feat.iloc[hist_start:hist_end].copy())
            retrains += 1

        row = test_df.iloc[i]
        ts = str(row["timestamp"])
        price = float(row["close"])
        mark_prices = {symbol: price}
        pos = broker.get_position(symbol)

        if i > 0 and i % 24 == 0:
            risk.reset_daily(broker.total_equity(mark_prices))

        alerts = detector.inspect_bar(row)
        for alert in alerts:
            anomalies_log.append(alert.to_dict())

        if pos.quantity > 0:
            if pos.stop_loss > 0 and price <= pos.stop_loss:
                broker.execute_market_order(ts, symbol, Side.SELL, pos.quantity, price, reason="STOP_LOSS")
            elif pos.take_profit > 0 and price >= pos.take_profit:
                broker.execute_market_order(ts, symbol, Side.SELL, pos.quantity, price, reason="TAKE_PROFIT")

        eq = broker.total_equity(mark_prices)
        if equity_records:
            prev_eq = float(equity_records[-1]["equity"])
            if prev_eq > 0:
                ret_hist.append((eq - prev_eq) / prev_eq)
        exp_notional = broker.total_exposure_notional(mark_prices)
        risk.update_equity(eq, exp_notional, ret_hist[-90:])

        has_critical = any(a.severity.value == "CRITICAL" for a in alerts)
        signal = ai.generate_signal(row)

        if signal.action == SignalAction.BUY and pos.quantity == 0 and not has_critical:
            qty = risk.calculate_order_quantity(signal, eq, broker.cash, exp_notional)
            ok, _ = risk.validate_order(symbol, Side.BUY, qty, price, eq, pos.quantity)
            if ok and qty > 0:
                broker.execute_market_order(
                    ts, symbol, Side.BUY, qty, price,
                    stop_loss=signal.stop_loss, take_profit=signal.take_profit,
                    reason=f"AI_BUY_v2(conf={signal.confidence:.2f})",
                )
        elif signal.action == SignalAction.SELL and pos.quantity > 0:
            broker.execute_market_order(ts, symbol, Side.SELL, pos.quantity, price, reason=f"AI_SELL_v2(conf={signal.confidence:.2f})")

        eq_after = broker.total_equity(mark_prices)
        equity_records.append({
            "timestamp": ts,
            "close": price,
            "equity": round(eq_after, 2),
            "cash": round(broker.cash, 2),
            "position_qty": round(broker.get_position(symbol).quantity, 6),
            "signal": signal.action.value,
            "confidence": signal.confidence,
        })

    eq_df = pd.DataFrame(equity_records)
    returns = eq_df["equity"].pct_change().fillna(0.0).to_numpy()
    mean_r, std_r = float(np.mean(returns)), float(np.std(returns))
    downside = returns[returns < 0]
    down_std = float(np.std(downside)) if len(downside) > 0 else 0.0
    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0
    sortino = (mean_r / down_std * math.sqrt(periods_per_year)) if down_std > 1e-12 else 0.0

    running_max = eq_df["equity"].cummax()
    max_dd_pct = float(((running_max - eq_df["equity"]) / running_max.replace(0, np.nan)).fillna(0.0).max() * 100.0)
    final_eq = float(eq_df["equity"].iloc[-1])
    total_ret_pct = (final_eq / settings.initial_cash - 1.0) * 100.0

    pnls = broker.closed_trade_pnls
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if abs(sum(losses)) > 1e-9 else (sum(wins) if wins else 0.0)

    summary = BacktestSummary(
        symbol=symbol,
        bars_total=len(df_feat),
        bars_tested=len(test_df),
        initial_cash=settings.initial_cash,
        final_equity=round(final_eq, 2),
        total_return_pct=round(total_ret_pct, 2),
        benchmark_return_pct=round(bh_ret_pct, 2),
        alpha_vs_bh_pct=round(total_ret_pct - bh_ret_pct, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        var_95_pct=round(risk.var_95_pct * 100.0, 3),
        cvar_95_pct=round(risk.cvar_95_pct * 100.0, 3),
        trades_closed=len(pnls),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(pf, 3),
        total_fees_paid=round(broker.total_fees_paid, 2),
        anomalies_detected=len(anomalies_log),
        kill_switch_triggered=risk.status.kill_switch_active,
        train_accuracy=round(train_metrics["train_accuracy"] * 100.0, 2),
        walk_forward_retrains=retrains,
    )

    if export_dir:
        out_path = Path(export_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        safe_sym = symbol.replace("/", "_")
        eq_df.to_csv(out_path / f"equity_{safe_sym}.csv", index=False)
        (out_path / f"summary_{safe_sym}.json").write_text(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        stress = run_monte_carlo_stress(returns, settings.initial_cash)
        (out_path / f"stress_{safe_sym}.json").write_text(json.dumps(stress, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary, eq_df, anomalies_log
