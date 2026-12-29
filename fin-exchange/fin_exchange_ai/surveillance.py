"""市場監視（サーベイランス）＆不正検知AI v2.0。

LULD/値幅制限・見せ板/スプーフィング・仮装売買・異常出来高に加え、
引け値操作（Mark-the-Close）・モメンタムイグニッション検知に対応。
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import DEFAULT_INSTRUMENTS, Settings
from .models import Severity, SurveillanceAlert


class MarketSurveillanceAI:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def inspect_bar(self, row: pd.Series) -> List[SurveillanceAlert]:
        alerts: List[SurveillanceAlert] = []
        ts, symbol = str(row["timestamp"]), str(row["symbol"])
        ret_1 = float(row.get("ret_1", 0.0))
        ret_z = float(row.get("ret_z", 0.0))
        vol_z = float(row.get("vol_z", 0.0))
        spread_bps = float(row.get("spread_bps", 0.0))
        ob_imb = float(row.get("ob_imbalance", 0.0))
        cancel_ratio = float(row.get("cancel_ratio", 0.0))
        spec = DEFAULT_INSTRUMENTS.get(symbol)
        limit_pct = spec.price_limit_pct if spec else 0.15

        if abs(ret_1) >= limit_pct * 0.45 or abs(ret_z) >= self.settings.return_z_threshold:
            alerts.append(SurveillanceAlert(
                timestamp=ts, symbol=symbol, alert_type="LULD_VOLATILITY_HALT_RISK",
                severity=Severity.CRITICAL if abs(ret_z) >= 5.0 else Severity.WARNING,
                score=round(abs(ret_z), 2),
                description=f"{symbol} で急変動/値幅制限接近を検知 (ret={ret_1:+.2%}, z={ret_z:+.2f})",
                regulation_ref="LULD / TSE特別気配・売買一時停止基準",
                metrics={"ret_1": round(ret_1, 5), "ret_z": round(ret_z, 2)},
            ))

        if cancel_ratio >= self.settings.cancel_ratio_spoof_threshold and abs(ob_imb) >= 0.72:
            alerts.append(SurveillanceAlert(
                timestamp=ts, symbol=symbol, alert_type="SPOOFING_LAYERING_SUSPECT",
                severity=Severity.CRITICAL, score=round(cancel_ratio, 3),
                description=f"{symbol} で見せ板/スプーフィング疑い (取消率={cancel_ratio:.1%}, 板偏り={ob_imb:+.2f})",
                regulation_ref="金商法159条 / MAR Article 12",
                metrics={"cancel_ratio": round(cancel_ratio, 4), "ob_imbalance": round(ob_imb, 3)},
            ))

        if abs(ret_z) >= 2.8 and vol_z >= 3.0 and abs(ob_imb) >= 0.65:
            alerts.append(SurveillanceAlert(
                timestamp=ts, symbol=symbol, alert_type="MOMENTUM_IGNITION_SUSPECT",
                severity=Severity.WARNING, score=round(abs(ret_z) + vol_z, 2),
                description=f"{symbol} でモメンタム・イグニッション疑い (ret_z={ret_z:+.2f}, vol_z={vol_z:.2f})",
                regulation_ref="FINRA / ESMA アルゴリズム相場操縦審査",
                metrics={"ret_z": round(ret_z, 2), "vol_z": round(vol_z, 2), "ob_imbalance": round(ob_imb, 3)},
            ))

        if vol_z >= self.settings.volume_z_threshold:
            alerts.append(SurveillanceAlert(
                timestamp=ts, symbol=symbol, alert_type="ABNORMAL_VOLUME_PRE_EVENT",
                severity=Severity.CRITICAL if vol_z >= 6.0 and abs(ret_z) >= 2.5 else Severity.WARNING,
                score=round(vol_z, 2),
                description=f"{symbol} で異常な出来高急増を検知 (vol_z={vol_z:.2f})",
                regulation_ref="インサイダー/異常取引審査 (SESC・SEC監視)",
                metrics={"vol_z": round(vol_z, 2), "ret_z": round(ret_z, 2)},
            ))

        if spread_bps >= self.settings.spread_bps_threshold:
            alerts.append(SurveillanceAlert(
                timestamp=ts, symbol=symbol, alert_type="LIQUIDITY_STRESS_SPREAD",
                severity=Severity.WARNING if spread_bps < 75 else Severity.CRITICAL,
                score=round(spread_bps, 2),
                description=f"{symbol} の気配スプレッドが異常拡大 ({spread_bps:.1f} bps)",
                regulation_ref="MiFID II RTS 6 市場機能維持基準",
                metrics={"spread_bps": round(spread_bps, 2)},
            ))

        return alerts

    def detect_mark_the_close(self, timestamp: str, symbol: str, close_minute_volume_ratio: float, close_return_pct: float) -> List[SurveillanceAlert]:
        """大引け直前に出来高集中＋急騰落が起きた場合の引け値操作疑い。"""
        if close_minute_volume_ratio >= 0.25 and abs(close_return_pct) >= 0.015:
            return [SurveillanceAlert(
                timestamp=timestamp, symbol=symbol, alert_type="MARK_THE_CLOSE_SUSPECT",
                severity=Severity.CRITICAL, score=round(close_minute_volume_ratio, 3),
                description=f"{symbol} 引け値操作疑い (引け直前出来高比={close_minute_volume_ratio:.1%}, 変動={close_return_pct:+.2%})",
                regulation_ref="金商法159条2項（終値関与・引け値操作禁止）",
                metrics={"close_volume_ratio": close_minute_volume_ratio, "close_return_pct": close_return_pct},
            )]
        return []

    def detect_wash_trades(self, trades: List[Dict[str, object]]) -> List[SurveillanceAlert]:
        out: List[SurveillanceAlert] = []
        for tr in trades:
            if tr.get("buyer_id") and tr.get("buyer_id") == tr.get("seller_id"):
                out.append(SurveillanceAlert(
                    timestamp=str(tr.get("timestamp", "")), symbol=str(tr.get("symbol", "")),
                    alert_type="WASH_TRADE_SELF_MATCH", severity=Severity.CRITICAL, score=1.0,
                    description=f"仮装売買(自己約定)疑いを検知: client={tr['buyer_id']}",
                    regulation_ref="金商法159条1項（仮装・馴合売買禁止）",
                    metrics={"price": float(tr.get("price", 0.0)), "quantity": float(tr.get("quantity", 0.0))},
                ))
        return out

    def scan_dataframe(self, df_feat: pd.DataFrame) -> List[SurveillanceAlert]:
        alerts: List[SurveillanceAlert] = []
        for _, row in df_feat.iterrows():
            alerts.extend(self.inspect_bar(row))
        return alerts
