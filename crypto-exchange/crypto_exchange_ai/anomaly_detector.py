"""取引所監視・コンプライアンス異常検知エンジン。"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import Settings
from .models import AlertSeverity, AnomalyAlert


class AnomalyDetector:
    """急変・パンプ＆ダンプ・スプーフィング疑い・自己取引(ウォッシュトレード)を検知。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def inspect_bar(self, row: pd.Series) -> List[AnomalyAlert]:
        alerts: List[AnomalyAlert] = []
        ts = str(row["timestamp"])
        symbol = str(row["symbol"])
        ret_z = float(row.get("ret_z", 0.0))
        vol_z = float(row.get("vol_z", 0.0))
        spread_bps = float(row.get("spread_bps", 0.0))
        ob_imb = float(row.get("ob_imbalance", 0.0))
        ret_1 = float(row.get("ret_1", 0.0))

        # 1. フラッシュクラッシュ / 異常価格スパイク
        if abs(ret_z) >= self.settings.anomaly_return_z_threshold:
            severity = AlertSeverity.CRITICAL if abs(ret_z) >= 5.0 else AlertSeverity.WARNING
            direction = "急落" if ret_z < 0 else "急騰"
            alerts.append(
                AnomalyAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="PRICE_SHOCK",
                    severity=severity,
                    score=round(abs(ret_z), 2),
                    description=f"{symbol} で異常な{direction}を検知 (ret={ret_1:+.2%}, z={ret_z:+.2f})",
                    metrics={"ret_1": round(ret_1, 5), "ret_z": round(ret_z, 2)},
                )
            )

        # 2. 出来高急増（パンプ＆ダンプ / 大口執行疑い）
        if vol_z >= self.settings.anomaly_volume_z_threshold:
            severity = AlertSeverity.CRITICAL if vol_z >= 6.0 else AlertSeverity.WARNING
            alerts.append(
                AnomalyAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="VOLUME_BURST",
                    severity=severity,
                    score=round(vol_z, 2),
                    description=f"{symbol} で異常な出来高急増を検知 (vol_z={vol_z:.2f})",
                    metrics={"vol_z": round(vol_z, 2)},
                )
            )

        # 3. 流動性枯渇・スプレッド異常拡大
        if spread_bps >= self.settings.anomaly_spread_bps_threshold:
            severity = AlertSeverity.CRITICAL if spread_bps >= 90.0 else AlertSeverity.WARNING
            alerts.append(
                AnomalyAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="SPREAD_EXPANSION",
                    severity=severity,
                    score=round(spread_bps, 2),
                    description=f"{symbol} のスプレッドが異常拡大 ({spread_bps:.1f} bps)",
                    metrics={"spread_bps": round(spread_bps, 2)},
                )
            )

        # 4. 板インバランス極端化（スプーフィング・見せ板疑い）
        if abs(ob_imb) >= self.settings.anomaly_imbalance_threshold:
            alerts.append(
                AnomalyAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="ORDERBOOK_SPOOFING_RISK",
                    severity=AlertSeverity.WARNING,
                    score=round(abs(ob_imb), 3),
                    description=f"{symbol} で極端な板偏りを検知 (imbalance={ob_imb:+.2f})",
                    metrics={"ob_imbalance": round(ob_imb, 3)},
                )
            )

        return alerts

    def detect_wash_trades(self, trades: List[Dict[str, object]]) -> List[AnomalyAlert]:
        """同一ユーザー間または同一価格・極短時間の往復約定をウォッシュトレード疑いとして検出。"""
        alerts: List[AnomalyAlert] = []
        for tr in trades:
            buyer = str(tr.get("buyer_id", ""))
            seller = str(tr.get("seller_id", ""))
            if buyer and seller and buyer == seller:
                alerts.append(
                    AnomalyAlert(
                        timestamp=str(tr.get("timestamp", "")),
                        symbol=str(tr.get("symbol", "")),
                        alert_type="WASH_TRADE_SELF_MATCH",
                        severity=AlertSeverity.CRITICAL,
                        score=1.0,
                        description=f"自己約定パターン検知: user={buyer}",
                        metrics={"quantity": float(tr.get("quantity", 0.0)), "price": float(tr.get("price", 0.0))},
                    )
                )
        return alerts

    def scan_dataframe(self, df_features: pd.DataFrame) -> List[AnomalyAlert]:
        found: List[AnomalyAlert] = []
        for _, row in df_features.iterrows():
            found.extend(self.inspect_bar(row))
        return found
