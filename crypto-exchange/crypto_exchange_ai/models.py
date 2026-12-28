"""ドメインモデル定義。"""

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


class OrderStatus(str, Enum):
    NEW = "NEW"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class SignalAction(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class MarketRegime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGE_BOUND = "RANGE_BOUND"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"


class AlertSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class OHLCV:
    timestamp: str
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    bid_volume: float = 0.0
    ask_volume: float = 0.0
    spread_bps: float = 4.0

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
        data = asdict(self)
        data["action"] = self.action.value
        data["regime"] = self.regime.value
        return data


@dataclass
class Order:
    order_id: str
    timestamp: str
    symbol: str
    side: Side
    quantity: float
    requested_price: float
    filled_price: float = 0.0
    fee: float = 0.0
    slippage_cost: float = 0.0
    status: OrderStatus = OrderStatus.NEW
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["side"] = self.side.value
        data["status"] = self.status.value
        return data


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    stop_loss: float = 0.0
    take_profit: float = 0.0
    realized_pnl: float = 0.0

    def market_value(self, price: float) -> float:
        return self.quantity * price

    def unrealized_pnl(self, price: float) -> float:
        if self.quantity == 0:
            return 0.0
        return (price - self.avg_entry_price) * self.quantity

    def to_dict(self, mark_price: float | None = None) -> Dict[str, Any]:
        data = asdict(self)
        if mark_price is not None:
            data["mark_price"] = mark_price
            data["market_value"] = self.market_value(mark_price)
            data["unrealized_pnl"] = self.unrealized_pnl(mark_price)
        return data


@dataclass
class AnomalyAlert:
    timestamp: str
    symbol: str
    alert_type: str
    severity: AlertSeverity
    score: float
    description: str
    metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["severity"] = self.severity.value
        return data


@dataclass
class RiskStatus:
    kill_switch_active: bool = False
    kill_switch_reason: str = ""
    peak_equity: float = 0.0
    current_drawdown_pct: float = 0.0
    daily_start_equity: float = 0.0
    daily_pnl_pct: float = 0.0
    total_exposure_pct: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
