"""運用者・カスタマー向け AI アシスタント（オフライン決定論エンジン）。"""

from __future__ import annotations

from typing import Any, Dict

from .execution import PaperBroker
from .risk_manager import RiskManager
from .storage import Storage


class ExchangeAssistant:
    """取引所の残高・リスク・最新シグナル・異常アラートを日本語で説明するAIアシスタント。"""

    def __init__(self, broker: PaperBroker, risk: RiskManager, storage: Storage) -> None:
        self.broker = broker
        self.risk = risk
        self.storage = storage

    def answer(self, query: str, mark_prices: Dict[str, float]) -> Dict[str, Any]:
        q = query.strip().lower()
        snap = self.broker.snapshot(mark_prices)

        if any(k in q for k in ["残高", "資産", "ポートフォリオ", "portfolio", "balance", "pnl"]):
            pos_count = len(snap["positions"])
            reply = (
                f"現在の総資産は {snap['equity']:,.2f} USDT、現金残高は {snap['cash']:,.2f} USDT、"
                f"保有銘柄数は {pos_count} 件です。累計手数料は {snap['total_fees_paid']:,.2f} USDT です。"
            )
            return {"intent": "portfolio_status", "reply": reply, "data": snap}

        if any(k in q for k in ["リスク", "ドローダウン", "キルスイッチ", "risk", "kill"]):
            r = self.risk.status.to_dict()
            state = "発動中" if r["kill_switch_active"] else "正常（解除）"
            reply = (
                f"キルスイッチは{state}です。現在ドローダウンは {r['current_drawdown_pct']*100:.2f}%、"
                f"日次損益率は {r['daily_pnl_pct']*100:+.2f}%、エクスポージャーは {r['total_exposure_pct']*100:.2f}% です。"
            )
            return {"intent": "risk_status", "reply": reply, "data": r}

        if any(k in q for k in ["異常", "不正", "アラート", "警告", "anomaly", "alert"]):
            anomalies = self.storage.list_anomalies(limit=5)
            if not anomalies:
                return {"intent": "anomalies", "reply": "現在記録されている異常アラートはありません。", "data": []}
            latest = anomalies[0]
            reply = (
                f"直近の異常検知は {len(anomalies)} 件（表示上限5件）です。"
                f"最新: [{latest['severity']}] {latest['description']}"
            )
            return {"intent": "anomalies", "reply": reply, "data": anomalies}

        if any(k in q for k in ["シグナル", "売買", "予測", "ai", "signal"]):
            signals = self.storage.list_signals(limit=5)
            if not signals:
                return {"intent": "signals", "reply": "まだ生成された売買シグナルがありません。", "data": []}
            latest = signals[0]
            reply = (
                f"最新シグナルは {latest['symbol']} の {latest['action']} "
                f"(信頼度 {latest['confidence']*100:.1f}%, レジーム: {latest['regime']}) です。"
                f"根拠: {' / '.join(latest['reasons'][:2])}"
            )
            return {"intent": "signals", "reply": reply, "data": signals}

        reply = (
            "ポートフォリオ残高、リスク/キルスイッチ状態、最新のAI売買シグナル、または異常検知アラートについて回答できます。"
            "例:『現在のリスク状態を教えて』『最新のシグナルは？』『異常アラートを確認』"
        )
        return {"intent": "help", "reply": reply, "data": {}}
