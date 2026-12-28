"""金融・証券取引所向けドメインモデル。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    IOC = "IOC"
    FOK = "FOK"


class OrderStatus(str, Enum):
    NEW = "NEW"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class MarketRegime(str, Enum):
    BULL_TREND = "BULL_TREND"
    BEAR_TREND = "BEAR_TREND"
    RANGE = "RANGE"
    HIGH_VOL = "HIGH_VOL"
    HALT_RISK = "HALT_RISK"


class Severity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Order:
    order_id: str
    client_id: str
    symbol: str
    side: Side
    order_type: OrderType
    quantity: float
    price: float
    remaining_qty: float = 0.0
    filled_qty: float = 0.0
    avg_fill_price: float = 0.0
    fee: float = 0.0
    status: OrderStatus = OrderStatus.NEW
    timestamp: str = field(default_factory=utc_now_iso)
    reason: str = ""

    def __post_init__(self) -> None:
        if self.remaining_qty == 0.0 and self.filled_qty == 0.0:
            self.remaining_qty = self.quantity

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["side"] = self.side.value
        d["order_type"] = self.order_type.value
        d["status"] = self.status.value
        return d


@dataclass
class TradeFill:
    trade_id: str
    symbol: str
    buy_order_id: str
    sell_order_id: str
    buyer_id: str
    seller_id: str
    price: float
    quantity: float
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Signal:
    timestamp: str
    symbol: str
    action: SignalAction
    confidence: float
    ml_prob_up: float
    rule_score: float
    regime: MarketRegime
    price: float
    atr: float
    stop_loss: float
    take_profit: float
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["action"] = self.action.value
        d["regime"] = self.regime.value
        return d


@dataclass
class SurveillanceAlert:
    timestamp: str
    symbol: str
    alert_type: str
    severity: Severity
    score: float
    description: str
    regulation_ref: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    realized_pnl: float = 0.0

    def market_value(self, mark_price: float) -> float:
        return self.quantity * mark_price

    def unrealized_pnl(self, mark_price: float) -> float:
        if self.quantity == 0:
            return 0.0
        return (mark_price - self.avg_entry_price) * self.quantity

    def to_dict(self, mark_price: float | None = None) -> Dict[str, Any]:
        d = asdict(self)
        if mark_price is not None:
            d["mark_price"] = mark_price
            d["market_value"] = self.market_value(mark_price)
            d["unrealized_pnl"] = self.unrealized_pnl(mark_price)
        return d


@dataclass
class RiskStatus:
    kill_switch_active: bool = False
    kill_switch_reason: str = ""
    peak_equity: float = 0.0
    current_drawdown_pct: float = 0.0
    daily_start_equity: float = 0.0
    daily_pnl_pct: float = 0.0
    gross_exposure_pct: float = 0.0
    var_95_pct: float = 0.0
    es_95_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
