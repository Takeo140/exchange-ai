"""リスク管理・サーキットブレーカー・キルスイッチモジュール。"""

from __future__ import annotations

from typing import Tuple

from .config import Settings
from .models import RiskStatus, Side, Signal


class RiskManager:
    """ポジションサイジング、ドローダウン停止、日次損失制限、発注前審査を担当。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.status = RiskStatus(
            peak_equity=settings.initial_cash,
            daily_start_equity=settings.initial_cash,
        )

    def reset_daily(self, current_equity: float) -> None:
        self.status.daily_start_equity = max(current_equity, 1.0)
        self.status.daily_pnl_pct = 0.0

    def trigger_kill_switch(self, reason: str) -> None:
        self.status.kill_switch_active = True
        self.status.kill_switch_reason = reason

    def release_kill_switch(self) -> None:
        self.status.kill_switch_active = False
        self.status.kill_switch_reason = ""

    def update_equity(self, current_equity: float, total_exposure_notional: float) -> RiskStatus:
        if current_equity > self.status.peak_equity:
            self.status.peak_equity = current_equity

        peak = max(self.status.peak_equity, 1.0)
        dd = max(0.0, (peak - current_equity) / peak)
        self.status.current_drawdown_pct = round(dd, 5)

        day_start = max(self.status.daily_start_equity, 1.0)
        self.status.daily_pnl_pct = round((current_equity - day_start) / day_start, 5)
        self.status.total_exposure_pct = round(total_exposure_notional / max(current_equity, 1.0), 5)

        if not self.status.kill_switch_active:
            if dd >= self.settings.max_drawdown_pct:
                self.trigger_kill_switch(
                    f"最大ドローダウン制限到達 ({dd:.2%} >= {self.settings.max_drawdown_pct:.2%})"
                )
            elif self.status.daily_pnl_pct <= -self.settings.daily_loss_limit_pct:
                self.trigger_kill_switch(
                    f"日次損失制限到達 ({self.status.daily_pnl_pct:.2%} <= -{self.settings.daily_loss_limit_pct:.2%})"
                )

        return self.status

    def calculate_order_quantity(
        self,
        signal: Signal,
        equity: float,
        available_cash: float,
        current_exposure_notional: float,
    ) -> float:
        """ATRリスク基準とエクスポージャー上限の最小値で安全にロット算出。"""
        if signal.price <= 0 or equity <= 0:
            return 0.0

        risk_budget = equity * self.settings.max_risk_per_trade_pct
        stop_distance = abs(signal.price - signal.stop_loss) if signal.stop_loss > 0 else signal.atr * 2.0
        stop_distance = max(stop_distance, signal.price * 0.005)
        qty_by_risk = risk_budget / stop_distance

        max_symbol_notional = equity * self.settings.max_position_notional_pct
        remaining_portfolio_notional = max(0.0, equity * self.settings.max_total_exposure_pct - current_exposure_notional)
        notional_cap = min(max_symbol_notional, remaining_portfolio_notional, available_cash * 0.98)
        qty_by_cap = max(0.0, notional_cap / signal.price)

        return round(min(qty_by_risk, qty_by_cap), 6)

    def validate_order(
        self,
        symbol: str,
        side: Side,
        quantity: float,
        price: float,
        equity: float,
        current_position_qty: float,
    ) -> Tuple[bool, str]:
        """発注前チェック。拒否時は (False, 理由) を返す。"""
        if side == Side.BUY and self.status.kill_switch_active:
            return False, f"キルスイッチ発動中: {self.status.kill_switch_reason}"
        if quantity <= 0 or price <= 0:
            return False, "数量または価格が無効です"
        if side == Side.SELL and current_position_qty <= 0:
            return False, f"{symbol} の保有ポジションがありません（現物モード）"
        if side == Side.BUY:
            notional = quantity * price
            if notional > equity * (self.settings.max_position_notional_pct + 0.005):
                return False, "1銘柄の最大エクスポージャー上限を超過しています"
        return True, "OK"
