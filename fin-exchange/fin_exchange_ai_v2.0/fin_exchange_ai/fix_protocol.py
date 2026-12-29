"""FIX 4.4 軽量エンコーダ・デコーダ v2.0 (35=D/8/F/G・チェックサム検証対応)。"""

from __future__ import annotations

from typing import Dict

from .models import Order, OrderType, Side, utc_now_iso

SOH = "|"


def _checksum(body: str) -> str:
    return f"{sum(ord(ch) for ch in body) % 256:03d}"


def _wrap_fix(tags: list[tuple[str, str]]) -> str:
    body = SOH.join(f"{k}={v}" for k, v in tags) + SOH
    header = f"8=FIX.4.4{SOH}9={len(body)}{SOH}"
    return f"{header}{body}10={_checksum(header + body)}{SOH}"


def encode_new_order_single(order: Order) -> str:
    return _wrap_fix([
        ("35", "D"),
        ("11", order.order_id),
        ("1", order.client_id),
        ("55", order.symbol),
        ("54", "1" if order.side == Side.BUY else "2"),
        ("38", f"{order.quantity:.4f}"),
        ("40", "1" if order.order_type == OrderType.MARKET else "2"),
        ("44", f"{order.price:.4f}"),
        ("60", utc_now_iso()),
    ])


def encode_execution_report(order: Order) -> str:
    status_map = {"NEW": "0", "PARTIALLY_FILLED": "1", "FILLED": "2", "CANCELLED": "4", "REJECTED": "8"}
    return _wrap_fix([
        ("35", "8"),
        ("11", order.order_id),
        ("55", order.symbol),
        ("54", "1" if order.side == Side.BUY else "2"),
        ("39", status_map.get(order.status.value, "0")),
        ("14", f"{order.filled_qty:.4f}"),
        ("6", f"{order.avg_fill_price:.4f}"),
        ("151", f"{order.remaining_qty:.4f}"),
    ])


def encode_cancel_request(orig_order_id: str, cancel_id: str, symbol: str, side: Side) -> str:
    """FIX 35=F (OrderCancelRequest) を生成。"""
    return _wrap_fix([
        ("35", "F"),
        ("41", orig_order_id),
        ("11", cancel_id),
        ("55", symbol),
        ("54", "1" if side == Side.BUY else "2"),
        ("60", utc_now_iso()),
    ])


def parse_fix_message(raw: str) -> Dict[str, str]:
    sep = "\x01" if "\x01" in raw else SOH
    out: Dict[str, str] = {}
    for tok in raw.split(sep):
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def verify_checksum(raw: str) -> bool:
    """FIXメッセージのチェックサム(Tag 10)を検証。"""
    sep = "\x01" if "\x01" in raw else SOH
    marker = f"{sep}10="
    if marker not in raw:
        return False
    body_with_hdr, tail = raw.rsplit(marker, 1)
    expected = tail.split(sep, 1)[0].strip()
    return _checksum(body_with_hdr + sep) == expected
