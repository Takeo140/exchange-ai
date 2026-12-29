"""事前・事後リスク管理 v2.0（SEC 15c3-5 / MiFID II + ストレステスト）。"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .config import DEFAULT_INSTRUMENTS, Settings
from .models import RiskStatus, Side, Signal


class PreTradeRiskEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status = RiskStatus(
            peak_equity=settings.initial_cash,
            daily_start_equity=settings.initial_cash,
        )

    def trigger_kill_switch(self, reason: str) -> None:
        self.status.kill_switch_active = True
        self.status.kill_switch_reason = reason

    def release_kill_switch(self) -> None:
        self.status.kill_switch_active = False
        self.status.kill_switch_reason = ""

    def run_stress_scenarios(self, equity: float, gross_exposure: float) -> Dict[str, Dict[str, float]]:
        """主要ショックシナリオでの推定損失を算出。"""
        scenarios = {
            "flash_crash_10pct": -0.10,
            "equity_bear_20pct": -0.20,
            "fx_volatility_shock_5pct": -0.05,
            "liquidity_freeze_slippage_2pct": -0.02,
        }
        out: Dict[str, Dict[str, float]] = {}
        for name, shock in scenarios.items():
            pnl = round(gross_exposure * shock, 2)
            out[name] = {
                "shock_pct": shock * 100.0,
                "estimated_pnl": pnl,
                "post_shock_equity": round(equity + pnl, 2),
                "drawdown_pct": round(abs(pnl) / max(equity, 1.0) * 100.0, 2),
            }
        return out

    def update_portfolio_risk(self, equity: float, gross_exposure: float, recent_returns: List[float] | None = None) -> RiskStatus:
        if equity > self.status.peak_equity:
            self.status.peak_equity = equity
        peak = max(self.status.peak_equity, 1.0)
        dd = max(0.0, (peak - equity) / peak)
        day_s = max(self.status.daily_start_equity, 1.0)
        day_pnl = (equity - day_s) / day_s

        self.status.current_drawdown_pct = round(dd, 5)
        self.status.daily_pnl_pct = round(day_pnl, 5)
        self.status.gross_exposure_pct = round(gross_exposure / max(equity, 1.0), 5)

        if recent_returns and len(recent_returns) >= 15:
            arr = np.array(recent_returns, dtype=float)
            var95 = float(-np.percentile(arr, 5))
            tail = arr[arr <= -var95]
            es95 = float(-tail.mean()) if len(tail) > 0 else var95
            self.status.var_95_pct = round(max(0.0, var95), 5)
            self.status.es_95_pct = round(max(0.0, es95), 5)

        if not self.status.kill_switch_active:
            if dd >= self.settings.max_drawdown_pct:
                self.trigger_kill_switch(f"最大ドローダウン超過 ({dd:.2%} >= {self.settings.max_drawdown_pct:.2%})")
            elif day_pnl <= -self.settings.daily_loss_limit_pct:
                self.trigger_kill_switch(f"日次損失制限超過 ({day_pnl:.2%} <= -{self.settings.daily_loss_limit_pct:.2%})")
        return self.status

    def check_pre_trade_order(self, symbol: str, side: Side, quantity: float, price: float, reference_price: float, equity: float) -> Tuple[bool, str]:
        if side == Side.BUY and self.status.kill_switch_active:
            return False, f"キルスイッチ発動中: {self.status.kill_switch_reason}"
        if quantity <= 0 or price <= 0:
            return False, "数量または価格が無効です"
        notional = quantity * price
        if notional > self.settings.max_order_notional:
            return False, f"1注文最大想定元本を超過 ({notional:,.0f} > {self.settings.max_order_notional:,.0f})"
        if reference_price > 0:
            dev = abs(price - reference_price) / reference_price
            if dev > self.settings.fat_finger_collar_pct:
                return False, f"ファットフィンガー価格帯違反 (乖離 {dev:.2%} > ±{self.settings.fat_finger_collar_pct:.1%})"
            spec = DEFAULT_INSTRUMENTS.get(symbol)
            if spec and dev > spec.price_limit_pct:
                return False, f"値幅制限超過 (乖離 {dev:.2%} > ±{spec.price_limit_pct:.1%})"
        if notional > equity * (self.settings.max_symbol_exposure_pct + 0.01):
            return False, "1銘柄エクスポージャー上限超過"
        return True, "APPROVED"

    def size_position(self, signal: Signal, equity: float, available_cash: float, gross_exposure: float) -> float:
        if signal.price <= 0 or equity <= 0:
            return 0.0
        risk_budget = equity * self.settings.max_risk_per_trade_pct
        stop_dist = max(abs(signal.price - signal.stop_loss), signal.price * 0.004)
        qty_risk = risk_budget / stop_dist
        cap_notional = min(
            self.settings.max_order_notional,
            equity * self.settings.max_symbol_exposure_pct,
            max(0.0, equity * self.settings.max_gross_exposure_pct - gross_exposure),
            available_cash * 0.98,
        )
        return round(min(qty_risk, cap_notional / signal.price), 4)
