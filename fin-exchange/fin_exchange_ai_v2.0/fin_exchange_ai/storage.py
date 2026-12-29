"""SQLite 永続化＋SHA-256ハッシュチェーン改ざん検知監査ログ。"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

from .models import Order, Signal, SurveillanceAlert, utc_now_iso


class AuditStorage:
    """取引所コンプライアンス要件を意識した改ざん検知付き監査ストレージ。"""

    def __init__(self, db_path: str = "data/fin_exchange_ai.db") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id TEXT PRIMARY KEY,
                client_id TEXT,
                symbol TEXT,
                side TEXT,
                order_type TEXT,
                quantity REAL,
                price REAL,
                filled_qty REAL,
                avg_fill_price REAL,
                fee REAL,
                status TEXT,
                timestamp TEXT,
                reason TEXT
            );
            CREATE TABLE IF NOT EXISTS signals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                action TEXT,
                confidence REAL,
                ml_prob_up REAL,
                rule_score REAL,
                regime TEXT,
                price REAL,
                reasons_json TEXT
            );
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                alert_type TEXT,
                severity TEXT,
                score REAL,
                description TEXT,
                regulation_ref TEXT,
                metrics_json TEXT
            );
            CREATE TABLE IF NOT EXISTS audit_chain (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL,
                message TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                record_hash TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def _calc_hash(self, ts: str, category: str, message: str, payload_json: str, prev_hash: str) -> str:
        raw = f"{ts}|{category}|{message}|{payload_json}|{prev_hash}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def append_audit(self, category: str, message: str, payload: Dict[str, Any] | None = None) -> str:
        row = self.conn.execute("SELECT record_hash FROM audit_chain ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = str(row["record_hash"]) if row else "0" * 64
        ts = utc_now_iso()
        payload_json = json.dumps(payload or {}, ensure_ascii=False, sort_keys=True)
        rec_hash = self._calc_hash(ts, category, message, payload_json, prev_hash)
        self.conn.execute(
            """
            INSERT INTO audit_chain (timestamp, category, message, payload_json, prev_hash, record_hash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (ts, category, message, payload_json, prev_hash, rec_hash),
        )
        self.conn.commit()
        return rec_hash

    def verify_audit_chain(self) -> Tuple[bool, int, str]:
        """監査ログの全チェーン整合性を検証します。"""
        rows = self.conn.execute("SELECT * FROM audit_chain ORDER BY id ASC").fetchall()
        expected_prev = "0" * 64
        for idx, r in enumerate(rows):
            if r["prev_hash"] != expected_prev:
                return False, len(rows), f"id={r['id']} で prev_hash 不整合"
            calc = self._calc_hash(r["timestamp"], r["category"], r["message"], r["payload_json"], r["prev_hash"])
            if r["record_hash"] != calc:
                return False, len(rows), f"id={r['id']} で record_hash 改ざん検知"
            expected_prev = r["record_hash"]
        return True, len(rows), "OK"

    def save_order(self, o: Order) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO orders
            (order_id, client_id, symbol, side, order_type, quantity, price,
             filled_qty, avg_fill_price, fee, status, timestamp, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                o.order_id, o.client_id, o.symbol, o.side.value, o.order_type.value,
                o.quantity, o.price, o.filled_qty, o.avg_fill_price, o.fee,
                o.status.value, o.timestamp, o.reason,
            ),
        )
        self.conn.commit()
        self.append_audit("ORDER", f"{o.symbol} {o.side.value} {o.status.value}", o.to_dict())

    def save_signal(self, s: Signal) -> None:
        self.conn.execute(
            """
            INSERT INTO signals
            (timestamp, symbol, action, confidence, ml_prob_up, rule_score, regime, price, reasons_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                s.timestamp, s.symbol, s.action.value, s.confidence, s.ml_prob_up,
                s.rule_score, s.regime.value, s.price, json.dumps(s.reasons, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def save_alert(self, a: SurveillanceAlert) -> None:
        self.conn.execute(
            """
            INSERT INTO alerts
            (timestamp, symbol, alert_type, severity, score, description, regulation_ref, metrics_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                a.timestamp, a.symbol, a.alert_type, a.severity.value, a.score,
                a.description, a.regulation_ref, json.dumps(a.metrics, ensure_ascii=False),
            ),
        )
        self.conn.commit()
        self.append_audit("SURVEILLANCE", a.description, a.to_dict())

    def list_orders(self, limit: int = 30) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM orders ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def list_signals(self, limit: int = 30) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM signals ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["reasons"] = json.loads(item.pop("reasons_json") or "[]")
            out.append(item)
        return out

    def list_alerts(self, limit: int = 30) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["metrics"] = json.loads(item.pop("metrics_json") or "{}")
            out.append(item)
        return out

    def close(self) -> None:
        self.conn.close()
