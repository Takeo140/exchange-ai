"""金融・証券取引所向けバックテストエンジン。"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .ai_engine import ExchangeAIEngine
from .config import DEFAULT_INSTRUMENTS, Settings
from .features import compute_features
from .models import Side, SignalAction
from .risk_controls import PreTradeRiskEngine
from .surveillance import MarketSurveillanceAI


@dataclass
class BacktestReport:
    symbol: str
    asset_class: str
    bars_tested: int
    initial_cash: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    var_95_pct: float
    trades_closed: int
    win_rate_pct: float
    profit_factor: float
    total_fees: float
    surveillance_alerts: int
    train_accuracy_pct: float

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def run_backtest(
    df_raw: pd.DataFrame,
    settings: Settings,
    train_ratio: float = 0.45,
    periods_per_year: int = 252 * 6,
    export_dir: str | None = None,
) -> Tuple[BacktestReport, pd.DataFrame, List[Dict[str, object]]]:
    symbol = str(df_raw["symbol"].iloc[0])
    spec = DEFAULT_INSTRUMENTS.get(symbol)
    asset_class = spec.asset_class if spec else "equity"
    fee_bps = spec.exchange_fee_bps if spec else 1.5
    slip_bps = settings.default_slippage_bps

    feat = compute_features(df_raw)
    split = max(80, min(int(len(feat) * train_ratio), len(feat) - 30))
    train_df = feat.iloc[:split].copy()
    test_df = feat.iloc[split:].copy().reset_index(drop=True)

    ai = ExchangeAIEngine(settings)
    train_metrics = ai.train(train_df)
    surveillance = MarketSurveillanceAI(settings)
    risk = PreTradeRiskEngine(settings)

    cash = settings.initial_cash
    pos_qty = 0.0
    avg_entry = 0.0
    stop_loss = 0.0
    take_profit = 0.0
    total_fees = 0.0
    pnls: List[float] = []
    eq_rows: List[Dict[str, object]] = []
    alerts_out: List[Dict[str, object]] = []
    returns_hist: List[float] = []

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        ts = str(row["timestamp"])
        price = float(row["close"])

        alerts = surveillance.inspect_bar(row)
        for a in alerts:
            alerts_out.append(a.to_dict())
        has_critical = any(a.severity.value == "CRITICAL" for a in alerts)

        # ストップ・利確
        if pos_qty > 0 and ((stop_loss > 0 and price <= stop_loss) or (take_profit > 0 and price >= take_profit)):
            fill_p = price * (1.0 - slip_bps / 10_000.0)
            fee = pos_qty * fill_p * (fee_bps / 10_000.0)
            pnl = (fill_p - avg_entry) * pos_qty - fee
            cash += pos_qty * fill_p - fee
            total_fees += fee
            pnls.append(pnl)
            pos_qty = avg_entry = stop_loss = take_profit = 0.0

        eq = cash + pos_qty * price
        if eq_rows:
            prev_eq = float(eq_rows[-1]["equity"])
            if prev_eq > 0:
                returns_hist.append((eq - prev_eq) / prev_eq)
        risk.update_portfolio_risk(eq, pos_qty * price, returns_hist[-60:])

        sig = ai.generate_signal(row)
        if sig.action == SignalAction.BUY and pos_qty == 0 and not has_critical:
            qty = risk.size_position(sig, eq, cash, pos_qty * price)
            ok, _ = risk.check_pre_trade_order(symbol, Side.BUY, qty, price, price, eq)
            if ok and qty > 0:
                fill_p = price * (1.0 + slip_bps / 10_000.0)
                fee = qty * fill_p * (fee_bps / 10_000.0)
                if qty * fill_p + fee <= cash:
                    cash -= qty * fill_p + fee
                    total_fees += fee
                    pos_qty, avg_entry = qty, fill_p
                    stop_loss, take_profit = sig.stop_loss, sig.take_profit
        elif sig.action == SignalAction.SELL and pos_qty > 0:
            fill_p = price * (1.0 - slip_bps / 10_000.0)
            fee = pos_qty * fill_p * (fee_bps / 10_000.0)
            pnl = (fill_p - avg_entry) * pos_qty - fee
            cash += pos_qty * fill_p - fee
            total_fees += fee
            pnls.append(pnl)
            pos_qty = avg_entry = stop_loss = take_profit = 0.0

        eq_after = cash + pos_qty * price
        eq_rows.append({"timestamp": ts, "close": price, "equity": round(eq_after, 2), "signal": sig.action.value})

    eq_df = pd.DataFrame(eq_rows)
    rets = eq_df["equity"].pct_change().fillna(0.0).to_numpy()
    mean_r, std_r = float(rets.mean()), float(rets.std())
    dn = rets[rets < 0]
    dn_std = float(dn.std()) if len(dn) > 0 else 0.0
    sharpe = (mean_r / std_r * math.sqrt(periods_per_year)) if std_r > 1e-12 else 0.0
    sortino = (mean_r / dn_std * math.sqrt(periods_per_year)) if dn_std > 1e-12 else 0.0

    peak = eq_df["equity"].cummax()
    max_dd = float(((peak - eq_df["equity"]) / peak.replace(0, np.nan)).fillna(0.0).max() * 100.0)
    final_eq = float(eq_df["equity"].iloc[-1])

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    win_rate = (len(wins) / len(pnls) * 100.0) if pnls else 0.0
    pf = (sum(wins) / abs(sum(losses))) if abs(sum(losses)) > 1e-9 else (sum(wins) if wins else 0.0)

    report = BacktestReport(
        symbol=symbol,
        asset_class=asset_class,
        bars_tested=len(test_df),
        initial_cash=settings.initial_cash,
        final_equity=round(final_eq, 2),
        total_return_pct=round((final_eq / settings.initial_cash - 1.0) * 100.0, 2),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 3),
        sortino_ratio=round(sortino, 3),
        var_95_pct=round(risk.status.var_95_pct * 100.0, 3),
        trades_closed=len(pnls),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(pf, 3),
        total_fees=round(total_fees, 2),
        surveillance_alerts=len(alerts_out),
        train_accuracy_pct=round(train_metrics["train_accuracy"] * 100.0, 2),
    )

    if export_dir:
        out = Path(export_dir)
        out.mkdir(parents=True, exist_ok=True)
        safe = symbol.replace("/", "_").replace(".", "_")
        eq_df.to_csv(out / f"equity_{safe}.csv", index=False)
        (out / f"report_{safe}.json").write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    return report, eq_df, alerts_out
