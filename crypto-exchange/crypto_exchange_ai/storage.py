"""SQLite 永続化ストレージモジュール。注文・シグナル・異常検知・監査ログを保存します。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

from .models import AnomalyAlert, Order, Signal, utc_now_iso


class Storage:
    """軽量 SQLite 監査・履歴ストレージ。"""

    def __init__(self, db_path: str = "data/crypto_exchange_ai.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                quantity REAL NOT NULL,
                requested_price REAL NOT NULL,
                filled_price REAL NOT NULL,
                fee REAL NOT NULL,
                slippage_cost REAL NOT NULL,
                status TEXT NOT NULL,
                reason TEXT
            );

            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                action TEXT NOT NULL,
                confidence REAL NOT NULL,
                ml_prob_up REAL NOT NULL,
                rule_score REAL NOT NULL,
                regime TEXT NOT NULL,
                price REAL NOT NULL,
                atr REAL NOT NULL,
                stop_loss REAL NOT NULL,
                take_profit REAL NOT NULL,
                reasons_json TEXT
            );

            CREATE TABLE IF NOT EXISTS anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                score REAL NOT NULL,
                description TEXT NOT NULL,
                metrics_json TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                payload_json TEXT
            );
            """
        )
        self.conn.commit()

    def save_order(self, order: Order) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO orders
            (order_id, timestamp, symbol, side, quantity, requested_price,
             filled_price, fee, slippage_cost, status, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order.order_id,
                order.timestamp,
                order.symbol,
                order.side.value,
                order.quantity,
                order.requested_price,
                order.filled_price,
                order.fee,
                order.slippage_cost,
                order.status.value,
                order.reason,
            ),
        )
        self.conn.commit()

    def save_signal(self, signal: Signal) -> None:
        self.conn.execute(
            """
            INSERT INTO signals
            (timestamp, symbol, action, confidence, ml_prob_up, rule_score,
             regime, price, atr, stop_loss, take_profit, reasons_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                signal.timestamp,
                signal.symbol,
                signal.action.value,
                signal.confidence,
                signal.ml_prob_up,
                signal.rule_score,
                signal.regime.value,
                signal.price,
                signal.atr,
                signal.stop_loss,
                signal.take_profit,
                json.dumps(signal.reasons, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def save_anomaly(self, alert: AnomalyAlert) -> None:
        self.conn.execute(
            """
            INSERT INTO anomalies
            (timestamp, symbol, alert_type, severity, score, description, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert.timestamp,
                alert.symbol,
                alert.alert_type,
                alert.severity.value,
                alert.score,
                alert.description,
                json.dumps(alert.metrics, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def log_audit(self, category: str, message: str, payload: Dict[str, Any] | None = None) -> None:
        self.conn.execute(
            """
            INSERT INTO audit_events (timestamp, category, message, payload_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                utc_now_iso(),
                category,
                message,
                json.dumps(payload or {}, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def list_orders(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM orders ORDER BY timestamp DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]

    def list_signals(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        result: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["reasons"] = json.loads(item.pop("reasons_json") or "[]")
            result.append(item)
        return result

    def list_anomalies(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM anomalies ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        result: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
            result.append(item)
        return result

    def list_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        result: List[Dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["payload"] = json.loads(item.pop("payload_json") or "{}")
            result.append(item)
        return result

    def close(self) -> None:
        self.conn.close()
