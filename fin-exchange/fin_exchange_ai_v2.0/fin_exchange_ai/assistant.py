"""証券・金融取引所オペレーション向けAIアシスタント（日本語・オフライン決定論）。"""

from __future__ import annotations

from typing import Any, Dict

from .orderbook import OrderBook
from .risk_controls import PreTradeRiskEngine
from .storage import AuditStorage


class FinExchangeAssistant:
    def __init__(self, risk: PreTradeRiskEngine, storage: AuditStorage, books: Dict[str, OrderBook]) -> None:
        self.risk = risk
        self.storage = storage
        self.books = books

    def answer(self, query: str) -> Dict[str, Any]:
        q = query.strip().lower()
        if any(k in q for k in ["リスク", "var", "ドローダウン", "キル", "risk"]):
            r = self.risk.status.to_dict()
            state = "発動中" if r["kill_switch_active"] else "正常（解除）"
            return {
                "intent": "risk_status",
                "reply": (
                    f"キルスイッチは{state}です。現在DD: {r['current_drawdown_pct']*100:.2f}% / "
                    f"95% VaR: {r['var_95_pct']*100:.3f}% / 95% ES: {r['es_95_pct']*100:.3f}% / "
                    f"グロスエクスポージャー: {r['gross_exposure_pct']*100:.2f}% です。"
                ),
                "data": r,
            }

        if any(k in q for k in ["監査", "改ざん", "ハッシュ", "audit", "chain"]):
            ok, count, msg = self.storage.verify_audit_chain()
            return {
                "intent": "audit_integrity",
                "reply": f"監査ログ整合性検証: {'正常' if ok else '異常検知'}（レコード数: {count}, 詳細: {msg}）。",
                "data": {"valid": ok, "records": count, "detail": msg},
            }

        if any(k in q for k in ["監視", "不正", "見せ板", "アラート", "alert", "surveillance"]):
            alerts = self.storage.list_alerts(limit=5)
            if not alerts:
                return {"intent": "surveillance", "reply": "現在記録されている監視アラートはありません。", "data": []}
            top = alerts[0]
            return {
                "intent": "surveillance",
                "reply": f"最新監視アラート({len(alerts)}件表示): [{top['severity']}] {top['description']}（参照: {top['regulation_ref']}）",
                "data": alerts,
            }

        if any(k in q for k in ["板", "気配", "スプレッド", "book", "depth"]):
            depths = {sym: b.depth(3) for sym, b in list(self.books.items())[:3]}
            lines = [f"{s}: mid={d['mid_price']} spread={d['spread_bps']}bps imb={d['imbalance']:+.2f}" for s, d in depths.items()]
            return {"intent": "orderbook", "reply": "主要銘柄の板状況: " + " / ".join(lines), "data": depths}

        if any(k in q for k in ["シグナル", "ai", "予測", "signal"]):
            sigs = self.storage.list_signals(limit=3)
            if not sigs:
                return {"intent": "signals", "reply": "まだAIシグナル履歴はありません。", "data": []}
            top = sigs[0]
            return {
                "intent": "signals",
                "reply": f"最新AIシグナル: {top['symbol']} {top['action']} (信頼度 {top['confidence']*100:.1f}%, レジーム: {top['regime']})",
                "data": sigs,
            }

        return {
            "intent": "help",
            "reply": "『リスク状態』『板状況』『監視アラート』『監査ログ検証』『最新シグナル』について回答できます。",
            "data": {},
        }
