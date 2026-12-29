"""取引所監視・コンプライアンス異常検知エンジン v2.0。

価格急変・出来高スパイク・スプレッド異常・板偏り・ウォッシュトレードに加え、
資金調達率（Funding Rate）異常・取引所間乖離（裁定/異常値）検知に対応。
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import Settings
from .models import AlertSeverity, AnomalyAlert


class AnomalyDetector:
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

    def detect_funding_squeeze(self, timestamp: str, symbol: str, funding_rate_8h: float, threshold: float = 0.0015) -> List[AnomalyAlert]:
        """無期限先物 Funding Rate 極端化によるショート/ロングスクイーズ予兆を検知。"""
        if abs(funding_rate_8h) < threshold:
            return []
        side = "ロング過熱(下押し注意)" if funding_rate_8h > 0 else "ショート過熱(踏み上げ注意)"
        return [
            AnomalyAlert(
                timestamp=timestamp,
                symbol=symbol,
                alert_type="FUNDING_RATE_EXTREME",
                severity=AlertSeverity.CRITICAL if abs(funding_rate_8h) >= threshold * 2 else AlertSeverity.WARNING,
                score=round(abs(funding_rate_8h) * 10_000, 2),
                description=f"{symbol} 資金調達率異常 ({funding_rate_8h:+.4%}) — {side}",
                metrics={"funding_rate_8h": funding_rate_8h},
            )
        ]

    def detect_cross_venue_dislocation(self, timestamp: str, symbol: str, venue_prices: Dict[str, float], bps_threshold: float = 50.0) -> List[AnomalyAlert]:
        """複数取引所間の価格乖離（オラクル異常 / 裁定機会）を検知。"""
        if len(venue_prices) < 2:
            return []
        vals = list(venue_prices.values())
        mid = sum(vals) / len(vals)
        if mid <= 0:
            return []
        spread_bps = (max(vals) - min(vals)) / mid * 10_000.0
        if spread_bps < bps_threshold:
            return []
        return [
            AnomalyAlert(
                timestamp=timestamp,
                symbol=symbol,
                alert_type="CROSS_VENUE_DISLOCATION",
                severity=AlertSeverity.CRITICAL if spread_bps >= bps_threshold * 2 else AlertSeverity.WARNING,
                score=round(spread_bps, 2),
                description=f"{symbol} 取引所間価格乖離 {spread_bps:.1f} bps を検知",
                metrics={"dislocation_bps": round(spread_bps, 2)},
            )
        ]

    def detect_wash_trades(self, trades: List[Dict[str, object]]) -> List[AnomalyAlert]:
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
