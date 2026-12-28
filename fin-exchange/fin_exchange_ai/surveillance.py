"""証券・金融取引所向け市場監視（マーケットサーベイランス）＆不正検知AI。"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import DEFAULT_INSTRUMENTS, Settings
from .models import Severity, SurveillanceAlert


class MarketSurveillanceAI:
    """相場操縦・見せ板・自己約定・値幅制限/LULD・公表前異常取引を監視。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def inspect_bar(self, row: pd.Series) -> List[SurveillanceAlert]:
        alerts: List[SurveillanceAlert] = []
        ts = str(row["timestamp"])
        symbol = str(row["symbol"])
        ret_1 = float(row.get("ret_1", 0.0))
        ret_z = float(row.get("ret_z", 0.0))
        vol_z = float(row.get("vol_z", 0.0))
        spread_bps = float(row.get("spread_bps", 0.0))
        ob_imb = float(row.get("ob_imbalance", 0.0))
        cancel_ratio = float(row.get("cancel_ratio", 0.0))

        spec = DEFAULT_INSTRUMENTS.get(symbol)
        limit_pct = spec.price_limit_pct if spec else 0.15

        # 1. LULD / 値幅制限・サーキットブレーカー監視
        if abs(ret_1) >= limit_pct * 0.45 or abs(ret_z) >= self.settings.return_z_threshold:
            sev = Severity.CRITICAL if abs(ret_z) >= 5.0 else Severity.WARNING
            alerts.append(
                SurveillanceAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="LULD_VOLATILITY_HALT_RISK",
                    severity=sev,
                    score=round(abs(ret_z), 2),
                    description=f"{symbol} で急変動/値幅制限接近を検知 (ret={ret_1:+.2%}, z={ret_z:+.2f})",
                    regulation_ref="LULD / TSE特別気配・売買一時停止基準",
                    metrics={"ret_1": round(ret_1, 5), "ret_z": round(ret_z, 2)},
                )
            )

        # 2. 見せ板・スプーフィング（高取消率＋極端な板偏り）
        if cancel_ratio >= self.settings.cancel_ratio_spoof_threshold and abs(ob_imb) >= 0.72:
            alerts.append(
                SurveillanceAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="SPOOFING_LAYERING_SUSPECT",
                    severity=Severity.CRITICAL,
                    score=round(cancel_ratio, 3),
                    description=f"{symbol} で見せ板/スプーフィング疑い (取消率={cancel_ratio:.1%}, 板偏り={ob_imb:+.2f})",
                    regulation_ref="金商法159条 / MAR Article 12",
                    metrics={"cancel_ratio": round(cancel_ratio, 4), "ob_imbalance": round(ob_imb, 3)},
                )
            )

        # 3. 重要事実公表前・異常出来高急増
        if vol_z >= self.settings.volume_z_threshold:
            sev = Severity.CRITICAL if vol_z >= 6.0 and abs(ret_z) >= 2.5 else Severity.WARNING
            alerts.append(
                SurveillanceAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="ABNORMAL_VOLUME_PRE_EVENT",
                    severity=sev,
                    score=round(vol_z, 2),
                    description=f"{symbol} で異常な出来高急増を検知 (vol_z={vol_z:.2f})",
                    regulation_ref="インサイダー/異常取引審査 (SESC・SEC監視)",
                    metrics={"vol_z": round(vol_z, 2), "ret_z": round(ret_z, 2)},
                )
            )

        # 4. 流動性枯渇・スプレッド異常拡大
        if spread_bps >= self.settings.spread_bps_threshold:
            alerts.append(
                SurveillanceAlert(
                    timestamp=ts,
                    symbol=symbol,
                    alert_type="LIQUIDITY_STRESS_SPREAD",
                    severity=Severity.WARNING if spread_bps < 75 else Severity.CRITICAL,
                    score=round(spread_bps, 2),
                    description=f"{symbol} の気配スプレッドが異常拡大 ({spread_bps:.1f} bps)",
                    regulation_ref="MiFID II RTS 6 市場機能維持基準",
                    metrics={"spread_bps": round(spread_bps, 2)},
                )
            )

        return alerts

    def detect_wash_trades(self, trades: List[Dict[str, object]]) -> List[SurveillanceAlert]:
        out: List[SurveillanceAlert] = []
        for tr in trades:
            if tr.get("buyer_id") and tr.get("buyer_id") == tr.get("seller_id"):
                out.append(
                    SurveillanceAlert(
                        timestamp=str(tr.get("timestamp", "")),
                        symbol=str(tr.get("symbol", "")),
                        alert_type="WASH_TRADE_SELF_MATCH",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        description=f"仮装売買(自己約定)疑いを検知: client={tr['buyer_id']}",
                        regulation_ref="金商法159条1項（仮装・馴合売買禁止）",
                        metrics={"price": float(tr.get("price", 0.0)), "quantity": float(tr.get("quantity", 0.0))},
                    )
                )
        return out

    def scan_dataframe(self, df_feat: pd.DataFrame) -> List[SurveillanceAlert]:
        alerts: List[SurveillanceAlert] = []
        for _, row in df_feat.iterrows():
            alerts.extend(self.inspect_bar(row))
        return alerts
