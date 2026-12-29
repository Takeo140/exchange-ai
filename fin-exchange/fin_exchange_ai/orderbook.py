"""価格時間優先（FIFO）マッチングエンジン・自己約定防止（SMP）・板寄せ（Call Auction）v2.0。"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .models import Order, OrderStatus, OrderType, Side, TradeFill, utc_now_iso


@dataclass
class BookOrder:
    order: Order
    seq: int


class OrderBook:
    def __init__(self, symbol: str, self_match_prevention: bool = True) -> None:
        self.symbol = symbol
        self.self_match_prevention = self_match_prevention
        self.bids: List[BookOrder] = []
        self.asks: List[BookOrder] = []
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
        return round((ba - bb) / ((bb + ba) / 2.0) * 10_000.0, 2)

    def imbalance(self, levels: int = 5) -> float:
        bv = sum(bo.order.remaining_qty for bo in self.bids[:levels])
        av = sum(bo.order.remaining_qty for bo in self.asks[:levels])
        return round((bv - av) / (bv + av), 4) if (bv + av) > 0 else 0.0

    def cancel_order(self, order_id: str) -> bool:
        for book in (self.bids, self.asks):
            for i, bo in enumerate(book):
                if bo.order.order_id == order_id:
                    bo.order.status = OrderStatus.CANCELLED
                    book.pop(i)
                    self.cancelled_count += 1
                    return True
        return False

    def mass_cancel_client(self, client_id: str) -> int:
        """切断時一括取消（Cancel-on-Disconnect / Kill Switch 連携）。"""
        removed = 0
        for book in (self.bids, self.asks):
            kept = []
            for bo in book:
                if bo.order.client_id == client_id:
                    bo.order.status = OrderStatus.CANCELLED
                    self.cancelled_count += 1
                    removed += 1
                else:
                    kept.append(bo)
            book[:] = kept
        return removed

    def cancel_ratio(self) -> float:
        return self.cancelled_count / max(self.submitted_count, 1)

    def queue_for_auction(self, order: Order) -> None:
        """板寄せ（Pre-Open / Closing Auction）用に即時約定せず板へ登録します。"""
        self._seq += 1
        self.submitted_count += 1
        (self.bids if order.side == Side.BUY else self.asks).append(BookOrder(order=order, seq=self._seq))
        self._sort_books()

    def solve_call_auction(self) -> Dict[str, object]:
        """東証・NYSE方式の板寄せ（Call Auction）均衡価格を算出（約定数量最大化・不均衡最小化）。"""
        candidate_prices = sorted({bo.order.price for bo in self.bids + self.asks})
        if not candidate_prices:
            return {"symbol": self.symbol, "clearing_price": None, "executable_volume": 0.0, "imbalance": 0.0}

        best_p, best_vol, best_imb = None, -1.0, float("inf")
        for p in candidate_prices:
            buy_qty = sum(bo.order.remaining_qty for bo in self.bids if bo.order.price >= p)
            sell_qty = sum(bo.order.remaining_qty for bo in self.asks if bo.order.price <= p)
            exec_vol = min(buy_qty, sell_qty)
            imb = abs(buy_qty - sell_qty)
            if exec_vol > best_vol or (exec_vol == best_vol and imb < best_imb):
                best_p, best_vol, best_imb = p, exec_vol, imb

        return {
            "symbol": self.symbol,
            "clearing_price": best_p,
            "executable_volume": round(max(best_vol, 0.0), 4),
            "imbalance": round(best_imb if best_imb < float("inf") else 0.0, 4),
        }

    def submit_order(self, order: Order) -> Tuple[Order, List[TradeFill]]:
        self.submitted_count += 1
        fills: List[TradeFill] = []
        opposite = self.asks if order.side == Side.BUY else self.bids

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
            maker = opposite[i].order
            if order.order_type != OrderType.MARKET:
                if order.side == Side.BUY and order.price < maker.price:
                    break
                if order.side == Side.SELL and order.price > maker.price:
                    break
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
            (self.bids if order.side == Side.BUY else self.asks).append(BookOrder(order=order, seq=self._seq))
            self._sort_books()
        return order, fills

    def depth(self, levels: int = 5) -> Dict[str, object]:
        def agg(book: List[BookOrder]) -> List[Dict[str, float]]:
            m: Dict[float, float] = {}
            for bo in book:
                m[bo.order.price] = m.get(bo.order.price, 0.0) + bo.order.remaining_qty
            return [{"price": p, "quantity": round(q, 4)} for p, q in list(m.items())[:levels]]

        return {
            "symbol": self.symbol,
            "best_bid": self.best_bid(),
            "best_ask": self.best_ask(),
            "mid_price": self.mid_price(),
            "spread_bps": self.spread_bps(),
            "imbalance": self.imbalance(levels),
            "bids": agg(self.bids),
            "asks": agg(self.asks),
            "cancel_ratio": round(self.cancel_ratio(), 4),
            "smp_blocked_count": self.smp_blocked_count,
        }


def seed_demo_orderbook(symbol: str, ref_price: float, tick_size: float = 1.0, lot_size: float = 100.0) -> OrderBook:
    book = OrderBook(symbol=symbol, self_match_prevention=True)
    for lvl in range(1, 6):
        book.submit_order(Order(f"SEED-B-{lvl}", f"MM-{lvl}", symbol, Side.BUY, OrderType.LIMIT, lot_size * lvl * 2, round(ref_price - lvl * tick_size, 4)))
        book.submit_order(Order(f"SEED-S-{lvl}", f"MM-{lvl}", symbol, Side.SELL, OrderType.LIMIT, lot_size * lvl * 2, round(ref_price + lvl * tick_size, 4)))
    return book
