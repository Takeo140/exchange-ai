"""注文執行エンジン（OMS）およびペーパートレーディングブローカー。"""

from __future__ import annotations

import uuid
from typing import Dict

from .config import Settings
from .models import Order, OrderStatus, Position, Side


class PaperBroker:
    """手数料・スリッページを考慮した現物ペーパートレーディングブローカー。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.cash: float = settings.initial_cash
        self.positions: Dict[str, Position] = {
            sym: Position(symbol=sym) for sym in settings.symbols
        }
        self.total_fees_paid: float = 0.0
        self.total_slippage_cost: float = 0.0
        self.closed_trade_pnls: list[float] = []

    def get_position(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol=symbol)
        return self.positions[symbol]

    def total_exposure_notional(self, mark_prices: Dict[str, float]) -> float:
        total = 0.0
        for sym, pos in self.positions.items():
            if pos.quantity > 0:
                px = mark_prices.get(sym, pos.avg_entry_price)
                total += abs(pos.quantity * px)
        return total

    def total_equity(self, mark_prices: Dict[str, float]) -> float:
        equity = self.cash
        for sym, pos in self.positions.items():
            if pos.quantity > 0:
                px = mark_prices.get(sym, pos.avg_entry_price)
                equity += pos.quantity * px
        return equity

    def execute_market_order(
        self,
        timestamp: str,
        symbol: str,
        side: Side,
        quantity: float,
        market_price: float,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        reason: str = "",
    ) -> Order:
        order_id = f"ORD-{uuid.uuid4().hex[:10].upper()}"
        pos = self.get_position(symbol)

        if quantity <= 0 or market_price <= 0:
            return Order(
                order_id=order_id,
                timestamp=timestamp,
                symbol=symbol,
                side=side,
                quantity=quantity,
                requested_price=market_price,
                status=OrderStatus.REJECTED,
                reason="無効な数量または価格",
            )

        slip_rate = self.settings.slippage_bps / 10_000.0
        fee_rate = self.settings.taker_fee_bps / 10_000.0

        if side == Side.BUY:
            fill_price = market_price * (1.0 + slip_rate)
            gross_cost = quantity * fill_price
            fee = gross_cost * fee_rate
            total_cost = gross_cost + fee
            if total_cost > self.cash:
                # 現金残高内に収まるよう調整
                max_qty = self.cash / (fill_price * (1.0 + fee_rate))
                if max_qty <= 1e-8:
                    return Order(
                        order_id=order_id,
                        timestamp=timestamp,
                        symbol=symbol,
                        side=side,
                        quantity=quantity,
                        requested_price=market_price,
                        status=OrderStatus.REJECTED,
                        reason="現金残高不足",
                    )
                quantity = round(max_qty, 6)
                gross_cost = quantity * fill_price
                fee = gross_cost * fee_rate
                total_cost = gross_cost + fee

            new_qty = pos.quantity + quantity
            pos.avg_entry_price = (
                (pos.avg_entry_price * pos.quantity + fill_price * quantity) / new_qty
            )
            pos.quantity = round(new_qty, 8)
            pos.stop_loss = stop_loss
            pos.take_profit = take_profit
            self.cash -= total_cost
            slippage_cost = (fill_price - market_price) * quantity

        else:
            sell_qty = min(quantity, pos.quantity)
            if sell_qty <= 1e-8:
                return Order(
                    order_id=order_id,
                    timestamp=timestamp,
                    symbol=symbol,
                    side=side,
                    quantity=quantity,
                    requested_price=market_price,
                    status=OrderStatus.REJECTED,
                    reason="売却可能数量なし",
                )
            quantity = round(sell_qty, 8)
            fill_price = market_price * (1.0 - slip_rate)
            gross_proceeds = quantity * fill_price
            fee = gross_proceeds * fee_rate
            net_proceeds = gross_proceeds - fee
            pnl = (fill_price - pos.avg_entry_price) * quantity - fee

            pos.realized_pnl += pnl
            pos.quantity = max(0.0, round(pos.quantity - quantity, 8))
            if pos.quantity <= 1e-8:
                pos.quantity = 0.0
                pos.avg_entry_price = 0.0
                pos.stop_loss = 0.0
                pos.take_profit = 0.0

            self.cash += net_proceeds
            self.closed_trade_pnls.append(pnl)
            slippage_cost = (market_price - fill_price) * quantity

        self.total_fees_paid += fee
        self.total_slippage_cost += slippage_cost

        return Order(
            order_id=order_id,
            timestamp=timestamp,
            symbol=symbol,
            side=side,
            quantity=quantity,
            requested_price=round(market_price, 4),
            filled_price=round(fill_price, 4),
            fee=round(fee, 4),
            slippage_cost=round(slippage_cost, 4),
            status=OrderStatus.FILLED,
            reason=reason,
        )

    def snapshot(self, mark_prices: Dict[str, float]) -> Dict[str, object]:
        positions_out = {
            sym: pos.to_dict(mark_prices.get(sym, pos.avg_entry_price))
            for sym, pos in self.positions.items()
            if pos.quantity > 0
        }
        return {
            "cash": round(self.cash, 2),
            "equity": round(self.total_equity(mark_prices), 2),
            "total_exposure": round(self.total_exposure_notional(mark_prices), 2),
            "total_fees_paid": round(self.total_fees_paid, 2),
            "total_slippage_cost": round(self.total_slippage_cost, 2),
            "positions": positions_out,
        }


class LiveExchangeAdapter:
    """実取引所（CCXT等）接続用アダプタ骨格。誤発注防止のため既定でロック済み。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.live_trading_enabled:
            raise PermissionError(
                "LIVE_TRADING_ENABLED=false のため実取引アダプタはロックされています。"
            )
        if not settings.exchange_api_key or not settings.exchange_api_secret:
            raise ValueError("EXCHANGE_API_KEY / EXCHANGE_API_SECRET が未設定です。")

    def submit_order(self, symbol: str, side: Side, quantity: float) -> Dict[str, object]:
        # 実運用時は ccxt や取引所公式REST/WebSocket SDK をここに組み込みます
        raise NotImplementedError(
            f"{self.settings.exchange_id} 向けライブ注文送信はセキュリティ上テンプレート実装です "
            f"(symbol={symbol}, side={side.value}, qty={quantity})"
        )
