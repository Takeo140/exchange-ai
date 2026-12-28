"""価格時間優先（FIFO）の板マッチングエンジン＆自己約定防止（SMP）。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .models import Order, OrderStatus, OrderType, Side, TradeFill, utc_now_iso


@dataclass
class BookOrder:
    order: Order
    seq: int


class OrderBook:
    """単一銘柄のL2板および価格時間優先マッチングエンジン。"""

    def __init__(self, symbol: str, self_match_prevention: bool = True) -> None:
        self.symbol = symbol
        self.self_match_prevention = self_match_prevention
        self.bids: List[BookOrder] = []  # 買い（価格降順, 時刻昇順）
        self.asks: List[BookOrder] = []  # 売り（価格昇順, 時刻昇順）
        self.trades: List[TradeFill] = []
        self._seq: int = 0
        self.cancelled_count: int = 0
        self.submitted_count: int = 0
        self.smp_blocked_count: int = 0

    def _sort_books(self) -> None:
        self.bids.sort(key=lambda bo: (-bo.order.price, bo.seq))
        self.asks.sort(key=lambda bo: (bo.order.price, bo.seq))

    def best_bid(self) -> float | None:
        return self.bids[0].order.price if self.bids else None

    def best_ask(self) -> float | None:
        return self.asks[0].order.price if self.asks else None

    def mid_price(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return bb if bb is not None else ba

    def spread_bps(self) -> float:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None or (bb + ba) <= 0:
            return 0.0
        mid = (bb + ba) / 2.0
        return round((ba - bb) / mid * 10_000.0, 2)

    def imbalance(self, levels: int = 5) -> float:
        bid_v = sum(bo.order.remaining_qty for bo in self.bids[:levels])
        ask_v = sum(bo.order.remaining_qty for bo in self.asks[:levels])
        denom = bid_v + ask_v
        return round((bid_v - ask_v) / denom, 4) if denom > 0 else 0.0

    def cancel_order(self, order_id: str) -> bool:
        for book in (self.bids, self.asks):
            for i, bo in enumerate(book):
                if bo.order.order_id == order_id:
                    bo.order.status = OrderStatus.CANCELLED
                    book.pop(i)
                    self.cancelled_count += 1
                    return True
        return False

    def cancel_ratio(self) -> float:
        return self.cancelled_count / max(self.submitted_count, 1)

    def submit_order(self, order: Order) -> Tuple[Order, List[TradeFill]]:
        """注文を板へ投入し、約定リストを返します。"""
        self.submitted_count += 1
        fills: List[TradeFill] = []
        opposite = self.asks if order.side == Side.BUY else self.bids

        # FOK事前チェック（全量約定可能か）
        if order.order_type == OrderType.FOK:
            avail = 0.0
            for bo in opposite:
                if order.side == Side.BUY and order.price > 0 and bo.order.price > order.price:
                    break
                if order.side == Side.SELL and order.price > 0 and bo.order.price < order.price:
                    break
                if self.self_match_prevention and bo.order.client_id == order.client_id:
                    continue
                avail += bo.order.remaining_qty
            if avail < order.remaining_qty:
                order.status = OrderStatus.CANCELLED
                order.reason = "FOK全量約定不可のためキャンセル"
                return order, fills

        i = 0
        total_notional = 0.0
        while order.remaining_qty > 1e-10 and i < len(opposite):
            maker_bo = opposite[i]
            maker = maker_bo.order

            # 指値価格条件
            if order.order_type != OrderType.MARKET:
                if order.side == Side.BUY and order.price < maker.price:
                    break
                if order.side == Side.SELL and order.price > maker.price:
                    break

            # 自己約定防止（Self-Match Prevention）
            if self.self_match_prevention and maker.client_id == order.client_id:
                self.smp_blocked_count += 1
                i += 1
                continue

            qty = min(order.remaining_qty, maker.remaining_qty)
            trade_price = maker.price
            order.remaining_qty = round(order.remaining_qty - qty, 8)
            order.filled_qty = round(order.filled_qty + qty, 8)
            maker.remaining_qty = round(maker.remaining_qty - qty, 8)
            maker.filled_qty = round(maker.filled_qty + qty, 8)
            total_notional += qty * trade_price

            maker.status = OrderStatus.FILLED if maker.remaining_qty <= 1e-10 else OrderStatus.PARTIALLY_FILLED
            fill = TradeFill(
                trade_id=f"TRD-{uuid.uuid4().hex[:10].upper()}",
                symbol=self.symbol,
                buy_order_id=order.order_id if order.side == Side.BUY else maker.order_id,
                sell_order_id=maker.order_id if order.side == Side.BUY else order.order_id,
                buyer_id=order.client_id if order.side == Side.BUY else maker.client_id,
                seller_id=maker.client_id if order.side == Side.BUY else order.client_id,
                price=trade_price,
                quantity=qty,
                timestamp=utc_now_iso(),
            )
            fills.append(fill)
            self.trades.append(fill)

            if maker.remaining_qty <= 1e-10:
                opposite.pop(i)
            else:
                i += 1

        if order.filled_qty > 0:
            order.avg_fill_price = round(total_notional / order.filled_qty, 6)

        if order.remaining_qty <= 1e-10:
            order.status = OrderStatus.FILLED
        elif order.order_type in (OrderType.MARKET, OrderType.IOC):
            order.status = OrderStatus.PARTIALLY_FILLED if order.filled_qty > 0 else OrderStatus.CANCELLED
            self.cancelled_count += 1
        else:
            order.status = OrderStatus.PARTIALLY_FILLED if order.filled_qty > 0 else OrderStatus.NEW
            self._seq += 1
            target = self.bids if order.side == Side.BUY else self.asks
            target.append(BookOrder(order=order, seq=self._seq))
            self._sort_books()

        return order, fills

    def depth(self, levels: int = 5) -> Dict[str, object]:
        def aggregate(book: List[BookOrder]) -> List[Dict[str, float]]:
            agg: Dict[float, float] = {}
            for bo in book:
                agg[bo.order.price] = agg.get(bo.order.price, 0.0) + bo.order.remaining_qty
            items = list(agg.items())
            return [{"price": p, "quantity": round(q, 4)} for p, q in items[:levels]]

        return {
            "symbol": self.symbol,
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "mid_price": self.mid_price(),
            "spread_bps": self.spread_bps(),
            "imbalance": self.imbalance(levels),
            "bids": aggregate(self.bids),
            "asks": aggregate(self.asks),
            "cancel_ratio": round(self.cancel_ratio(), 4),
            "smp_blocked_count": self.smp_blocked_count,
        }


def seed_demo_orderbook(symbol: str, ref_price: float, tick_size: float = 1.0, lot_size: float = 100.0) -> OrderBook:
    """デモ・検証用の板を構築します。"""
    book = OrderBook(symbol=symbol, self_match_prevention=True)
    for lvl in range(1, 6):
        bid_p = round(ref_price - lvl * tick_size, 4)
        ask_p = round(ref_price + lvl * tick_size, 4)
        qty = lot_size * (lvl * 2)
        book.submit_order(
            Order(f"SEED-B-{lvl}", f"MM-{lvl}", symbol, Side.BUY, OrderType.LIMIT, qty, bid_p)
        )
        book.submit_order(
            Order(f"SEED-S-{lvl}", f"MM-{lvl}", symbol, Side.SELL, OrderType.LIMIT, qty, ask_p)
        )
    return book
