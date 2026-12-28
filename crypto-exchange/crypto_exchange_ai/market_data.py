"""市場データモジュール。CSV読み込み・決定的シミュレータ・取引所コネクタIFを提供します。"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .models import OHLCV

DEFAULT_BASE_PRICES: Dict[str, float] = {
    "BTC/USDT": 92_000.0,
    "ETH/USDT": 3_400.0,
    "SOL/USDT": 210.0,
    "XRP/USDT": 2.40,
}


def generate_synthetic_market_data(
    symbol: str = "BTC/USDT",
    bars: int = 600,
    seed: int = 42,
    timeframe_minutes: int = 60,
    inject_anomalies: bool = True,
) -> pd.DataFrame:
    """レジーム切替（上昇・下降・レンジ・高ボラ）を伴う現実的な OHLCV+板不均衡データを生成。"""
    rng = np.random.default_rng(seed)
    base_price = DEFAULT_BASE_PRICES.get(symbol, 1_000.0)
    start_ts = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    prices = np.zeros(bars, dtype=float)
    prices[0] = base_price

    # 4フェーズのレジーム（トレンド・レンジ・調整・急変動）
    drift = 0.0004
    vol = 0.0085
    rows: List[Dict[str, object]] = []

    for i in range(bars):
        if i % 120 == 0 and i > 0:
            phase = rng.choice(["bull", "bear", "range", "volatile"], p=[0.35, 0.25, 0.25, 0.15])
            if phase == "bull":
                drift, vol = 0.0012, 0.009
            elif phase == "bear":
                drift, vol = -0.0010, 0.011
            elif phase == "range":
                drift, vol = 0.0000, 0.006
            else:
                drift, vol = 0.0002, 0.020

        ret = float(rng.normal(drift, vol))
        spread_bps = float(np.clip(rng.normal(4.0, 1.5), 1.5, 18.0))
        volume = float(np.exp(rng.normal(7.2, 0.45)) * (1.0 + abs(ret) * 45.0))
        bid_ratio = float(np.clip(0.5 + ret * 12.0 + rng.normal(0.0, 0.08), 0.08, 0.92))

        # 異常値イベントの注入（検証・監査デモ用）
        if inject_anomalies and bars > 300:
            if i == int(bars * 0.45):
                ret = -0.085
                volume *= 8.5
                spread_bps = 95.0
                bid_ratio = 0.06
            elif i == int(bars * 0.78):
                ret = 0.072
                volume *= 7.2
                spread_bps = 75.0
                bid_ratio = 0.94

        prev_close = prices[i - 1] if i > 0 else base_price
        open_p = prev_close * float(np.exp(rng.normal(0.0, vol * 0.15)))
        close_p = max(open_p * float(np.exp(ret)), 0.0001)
        wick_up = abs(float(rng.normal(0.0, vol * 0.55)))
        wick_dn = abs(float(rng.normal(0.0, vol * 0.55)))
        high_p = max(open_p, close_p) * (1.0 + wick_up)
        low_p = min(open_p, close_p) * (1.0 - wick_dn)
        prices[i] = close_p

        ts = (start_ts + timedelta(minutes=timeframe_minutes * i)).isoformat()
        rows.append(
            {
                "timestamp": ts,
                "symbol": symbol,
                "open": round(open_p, 4),
                "high": round(high_p, 4),
                "low": round(low_p, 4),
                "close": round(close_p, 4),
                "volume": round(volume, 4),
                "bid_volume": round(volume * bid_ratio, 4),
                "ask_volume": round(volume * (1.0 - bid_ratio), 4),
                "spread_bps": round(spread_bps, 2),
            }
        )

    return pd.DataFrame(rows)


def load_ohlcv_csv(path: str, symbol: str = "BTC/USDT") -> pd.DataFrame:
    """外部 CSV ファイルから OHLCV データを読み込みます。"""
    df = pd.read_csv(path)
    required = {"timestamp", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV に必須カラムが不足しています: {sorted(missing)}")
    if "symbol" not in df.columns:
        df["symbol"] = symbol
    if "bid_volume" not in df.columns:
        df["bid_volume"] = df["volume"] * 0.5
    if "ask_volume" not in df.columns:
        df["ask_volume"] = df["volume"] * 0.5
    if "spread_bps" not in df.columns:
        df["spread_bps"] = 5.0
    return df.sort_values("timestamp").reset_index(drop=True)


def save_ohlcv_csv(df: pd.DataFrame, path: str) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False, quoting=csv.QUOTE_MINIMAL)
    return str(target)


def df_to_bars(df: pd.DataFrame) -> List[OHLCV]:
    bars: List[OHLCV] = []
    for rec in df.to_dict(orient="records"):
        bars.append(
            OHLCV(
                timestamp=str(rec["timestamp"]),
                symbol=str(rec["symbol"]),
                open=float(rec["open"]),
                high=float(rec["high"]),
                low=float(rec["low"]),
                close=float(rec["close"]),
                volume=float(rec["volume"]),
                bid_volume=float(rec.get("bid_volume", 0.0)),
                ask_volume=float(rec.get("ask_volume", 0.0)),
                spread_bps=float(rec.get("spread_bps", 4.0)),
            )
        )
    return bars
