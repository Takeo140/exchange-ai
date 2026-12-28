"""FIX 4.4 軽量エンコーダ・デコーダ（金融取引所ゲートウェイ相互運用デモ）。"""

from __future__ import annotations

from typing import Dict

from .models import Order, OrderType, Side, utc_now_iso

SOH = "|"  # 可読性のため '|' 区切り（実回線では '\x01' を使用）


def _checksum(body: str) -> str:
    total = sum(ord(ch) for ch in body) % 256
    return f"{total:03d}"


def encode_new_order_single(order: Order) -> str:
    """FIX 35=D (NewOrderSingle) を生成します。"""
    side_tag = "1" if order.side == Side.BUY else "2"
    ord_type_tag = "1" if order.order_type == OrderType.MARKET else "2"
    tags = [
        ("35", "D"),
        ("11", order.order_id),
        ("1", order.client_id),
        ("55", order.symbol),
        ("54", side_tag),
        ("38", f"{order.quantity:.4f}"),
        ("40", ord_type_tag),
        ("44", f"{order.price:.4f}"),
        ("60", utc_now_iso()),
    ]
    body = SOH.join(f"{k}={v}" for k, v in tags) + SOH
    header = f"8=FIX.4.4{SOH}9={len(body)}{SOH}"
    cs = _checksum(header + body)
    return f"{header}{body}10={cs}{SOH}"


def encode_execution_report(order: Order) -> str:
    """FIX 35=8 (ExecutionReport) を生成します。"""
    status_map = {
        "NEW": "0",
        "PARTIALLY_FILLED": "1",
        "FILLED": "2",
        "CANCELLED": "4",
        "REJECTED": "8",
    }
    side_tag = "1" if order.side == Side.BUY else "2"
    tags = [
        ("35", "8"),
        ("11", order.order_id),
        ("55", order.symbol),
        ("54", side_tag),
        ("39", status_map.get(order.status.value, "0")),
        ("14", f"{order.filled_qty:.4f}"),
        ("6", f"{order.avg_fill_price:.4f}"),
        ("151", f"{order.remaining_qty:.4f}"),
    ]
    body = SOH.join(f"{k}={v}" for k, v in tags) + SOH
    header = f"8=FIX.4.4{SOH}9={len(body)}{SOH}"
    cs = _checksum(header + body)
    return f"{header}{body}10={cs}{SOH}"


def parse_fix_message(raw: str) -> Dict[str, str]:
    """FIX タグ=値 メッセージを辞書へ変換します。"""
    sep = "\x01" if "\x01" in raw else SOH
    result: Dict[str, str] = {}
    for token in raw.split(sep):
        if "=" in token:
            k, v = token.split("=", 1)
            result[k.strip()] = v.strip()
    return result
