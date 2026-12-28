"""設定管理モジュール。環境変数および .env から型安全に設定を読み込みます。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw is not None and raw.strip() != "" else default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else default


@dataclass
class Settings:
    """システム全体の設定。"""

    app_name: str = "CryptoExchange AI"
    environment: str = "paper"
    live_trading_enabled: bool = False
    base_currency: str = "USDT"
    symbols: List[str] = field(default_factory=lambda: ["BTC/USDT", "ETH/USDT", "SOL/USDT"])

    # 初期資金・コスト
    initial_cash: float = 100_000.0
    maker_fee_bps: float = 10.0   # 0.10%
    taker_fee_bps: float = 10.0   # 0.10%
    slippage_bps: float = 5.0     # 0.05%

    # リスク管理パラメータ
    max_risk_per_trade_pct: float = 0.015      # 1トレードあたり最大リスク 1.5%
    max_position_notional_pct: float = 0.30    # 1銘柄最大エクスポージャー 30%
    max_total_exposure_pct: float = 0.80       # ポートフォリオ合計最大 80%
    daily_loss_limit_pct: float = 0.05         # 1日最大損失 5%
    max_drawdown_pct: float = 0.15             # 最大ドローダウン 15% で自動停止
    atr_stop_multiplier: float = 2.0
    atr_take_profit_multiplier: float = 3.2

    # AIモデル
    min_signal_confidence: float = 0.56
    ml_learning_rate: float = 0.05
    ml_epochs: int = 350
    ml_l2_reg: float = 0.02
    model_path: str = "data/model_weights.json"

    # 異常検知閾値
    anomaly_return_z_threshold: float = 3.5
    anomaly_volume_z_threshold: float = 3.5
    anomaly_spread_bps_threshold: float = 60.0
    anomaly_imbalance_threshold: float = 0.82

    # 保存先
    db_path: str = "data/crypto_exchange_ai.db"
    output_dir: str = "data/reports"

    # 外部取引所API（Live実行時のみ使用）
    exchange_id: str = "binance"
    exchange_api_key: str = ""
    exchange_api_secret: str = ""

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> "Settings":
        if env_file:
            _load_dotenv(Path(env_file))
        symbols_raw = os.getenv("AI_SYMBOLS", "BTC/USDT,ETH/USDT,SOL/USDT")
        symbols = [s.strip() for s in symbols_raw.split(",") if s.strip()]
        return cls(
            environment=os.getenv("AI_ENV", "paper"),
            live_trading_enabled=_bool("LIVE_TRADING_ENABLED", False),
            base_currency=os.getenv("BASE_CURRENCY", "USDT"),
            symbols=symbols or ["BTC/USDT", "ETH/USDT", "SOL/USDT"],
            initial_cash=_float("INITIAL_CASH", 100_000.0),
            maker_fee_bps=_float("MAKER_FEE_BPS", 10.0),
            taker_fee_bps=_float("TAKER_FEE_BPS", 10.0),
            slippage_bps=_float("SLIPPAGE_BPS", 5.0),
            max_risk_per_trade_pct=_float("MAX_RISK_PER_TRADE_PCT", 0.015),
            max_position_notional_pct=_float("MAX_POSITION_NOTIONAL_PCT", 0.30),
            max_total_exposure_pct=_float("MAX_TOTAL_EXPOSURE_PCT", 0.80),
            daily_loss_limit_pct=_float("DAILY_LOSS_LIMIT_PCT", 0.05),
            max_drawdown_pct=_float("MAX_DRAWDOWN_PCT", 0.15),
            min_signal_confidence=_float("MIN_SIGNAL_CONFIDENCE", 0.56),
            ml_learning_rate=_float("ML_LEARNING_RATE", 0.05),
            ml_epochs=_int("ML_EPOCHS", 350),
            ml_l2_reg=_float("ML_L2_REG", 0.02),
            model_path=os.getenv("MODEL_PATH", "data/model_weights.json"),
            db_path=os.getenv("DB_PATH", "data/crypto_exchange_ai.db"),
            output_dir=os.getenv("OUTPUT_DIR", "data/reports"),
            exchange_id=os.getenv("EXCHANGE_ID", "binance"),
            exchange_api_key=os.getenv("EXCHANGE_API_KEY", ""),
            exchange_api_secret=os.getenv("EXCHANGE_API_SECRET", ""),
        )
