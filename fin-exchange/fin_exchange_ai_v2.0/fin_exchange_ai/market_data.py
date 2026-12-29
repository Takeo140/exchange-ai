"""金融・証券市場データシミュレータ＆CSVローダー。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import DEFAULT_INSTRUMENTS


def generate_market_data(
    symbol: str = "7203.T",
    bars: int = 500,
    seed: int = 42,
    timeframe_minutes: int = 60,
    inject_events: bool = True,
) -> pd.DataFrame:
    """株式・先物・FX・暗号資産の特性を反映したOHLCV+板+取消比率データを生成。"""
    spec = DEFAULT_INSTRUMENTS.get(symbol)
    base_price = spec.base_price if spec else 1_000.0
    asset_class = spec.asset_class if spec else "equity"

    rng = np.random.default_rng(seed)
    vol_map = {"equity": 0.008, "fx": 0.0035, "futures": 0.009, "crypto": 0.015, "etf": 0.006}
    base_vol = vol_map.get(asset_class, 0.008)
    drift = 0.0002

    start_ts = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    prev_close = base_price
    rows: List[Dict[str, object]] = []

    for i in range(bars):
        if i > 0 and i % 100 == 0:
            regime = rng.choice(["bull", "bear", "range", "vol"], p=[0.35, 0.25, 0.25, 0.15])
            if regime == "bull":
                drift, vol = 0.0009, base_vol
            elif regime == "bear":
                drift, vol = -0.0008, base_vol * 1.25
            elif regime == "range":
                drift, vol = 0.0, base_vol * 0.7
            else:
                drift, vol = 0.0, base_vol * 2.1
        else:
            vol = base_vol

        ret = float(rng.normal(drift, vol))
        volume = float(np.exp(rng.normal(8.0, 0.4)) * (1.0 + abs(ret) * 40.0))
        spread_bps = float(np.clip(rng.normal(3.5, 1.2), 0.5, 18.0))
        bid_ratio = float(np.clip(0.5 + ret * 10.0 + rng.normal(0.0, 0.07), 0.1, 0.9))
        cancel_ratio = float(np.clip(rng.normal(0.32, 0.10), 0.05, 0.75))

        if inject_events and bars > 250:
            # 急落・ストップ安リスク/LULDイベント
            if i == int(bars * 0.42):
                ret = -0.075
                volume *= 9.0
                spread_bps = 68.0
                bid_ratio = 0.08
            # スプーフィング（見せ板）疑惑イベント
            elif i == int(bars * 0.65):
                cancel_ratio = 0.93
                bid_ratio = 0.91
                volume *= 1.6
            # 公表前インサイダー型異常出来高・急騰
            elif i == int(bars * 0.82):
                ret = 0.068
                volume *= 7.5
                spread_bps = 52.0

        open_p = prev_close * float(np.exp(rng.normal(0.0, vol * 0.12)))
        close_p = max(open_p * float(np.exp(ret)), 0.0001)
        wick_up = abs(float(rng.normal(0.0, vol * 0.5)))
        wick_dn = abs(float(rng.normal(0.0, vol * 0.5)))
        high_p = max(open_p, close_p) * (1.0 + wick_up)
        low_p = min(open_p, close_p) * (1.0 - wick_dn)
        prev_close = close_p

        rows.append(
            {
                "timestamp": (start_ts + timedelta(minutes=timeframe_minutes * i)).isoformat(),
                "symbol": symbol,
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": round(volume, 2),
                "bid_volume": round(volume * bid_ratio, 2),
                "ask_volume": round(volume * (1.0 - bid_ratio), 2),
                "spread_bps": round(spread_bps, 2),
                "cancel_ratio": round(cancel_ratio, 4),
            }
        )

    return pd.DataFrame(rows)


def load_market_csv(path: str, symbol: str = "7203.T") -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"必須カラムが不足しています: {sorted(missing)}")
    if "symbol" not in df.columns:
        df["symbol"] = symbol
    if "bid_volume" not in df.columns:
        df["bid_volume"] = df["volume"] * 0.5
    if "ask_volume" not in df.columns:
        df["ask_volume"] = df["volume"] * 0.5
    if "spread_bps" not in df.columns:
        df["spread_bps"] = 3.5
    if "cancel_ratio" not in df.columns:
        df["cancel_ratio"] = 0.25
    return df.sort_values("timestamp").reset_index(drop=True)
