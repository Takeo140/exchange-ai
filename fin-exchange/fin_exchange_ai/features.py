"""金融時系列・マイクロストラクチャ特徴量計算。"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

FEATURE_COLUMNS: List[str] = [
    "ret_1",
    "ret_3",
    "ret_12",
    "ema_spread",
    "rsi_norm",
    "macd_hist_norm",
    "bb_pos",
    "atr_pct",
    "vol_z",
    "ob_imbalance",
]


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    vol = out["volume"].astype(float)

    out["ret_1"] = close.pct_change(1).fillna(0.0)
    out["ret_3"] = close.pct_change(3).fillna(0.0)
    out["ret_12"] = close.pct_change(12).fillna(0.0)

    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["ema_spread"] = (out["ema_12"] - out["ema_26"]) / (out["ema_26"] + 1e-12)

    delta = close.diff().fillna(0.0)
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / (loss + 1e-12)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi_norm"] = (out["rsi_14"] - 50.0) / 50.0

    macd = out["ema_12"] - out["ema_26"]
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_norm"] = (macd - sig) / (close + 1e-12)

    sma20 = close.rolling(20, min_periods=1).mean()
    std20 = close.rolling(20, min_periods=1).std().fillna(0.0)
    out["bb_pos"] = ((close - sma20) / (2.0 * std20 + 1e-12)).clip(-3.0, 3.0)

    prev_c = close.shift(1).fillna(close)
    tr = pd.concat([high - low, (high - prev_c).abs(), (low - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["atr_pct"] = out["atr_14"] / (close + 1e-12)

    out["realized_vol_24"] = out["ret_1"].rolling(24, min_periods=2).std().fillna(0.008)
    r_mean = out["ret_1"].rolling(48, min_periods=5).mean().fillna(0.0)
    r_std = out["ret_1"].rolling(48, min_periods=5).std().replace(0.0, np.nan).fillna(0.008)
    out["ret_z"] = ((out["ret_1"] - r_mean) / (r_std + 1e-12)).clip(-15.0, 15.0)

    v_mean = vol.rolling(48, min_periods=5).mean().fillna(vol.mean())
    v_std = vol.rolling(48, min_periods=5).std().replace(0.0, np.nan).fillna(vol.std() or 1.0)
    out["vol_z"] = ((vol - v_mean) / (v_std + 1e-12)).clip(-5.0, 15.0)

    bid_v = out["bid_volume"].astype(float) if "bid_volume" in out.columns else vol * 0.5
    ask_v = out["ask_volume"].astype(float) if "ask_volume" in out.columns else vol * 0.5
    out["ob_imbalance"] = (bid_v - ask_v) / (bid_v + ask_v + 1e-12)
    out["target_up"] = (close.shift(-1) > close).astype(float)
    out.replace([np.inf, -np.inf], 0.0, inplace=True)
    return out
