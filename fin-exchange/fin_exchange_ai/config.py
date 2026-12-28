"""金融・証券取引所向け設定管理モジュール。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


def _load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    return float(raw) if raw and raw.strip() else default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw and raw.strip() else default


@dataclass(frozen=True)
class InstrumentSpec:
    """銘柄仕様（証券・FX・先物・暗号資産を統一的に扱う）。"""

    symbol: str
    name: str
    asset_class: str          # equity | etf | fx | futures | crypto
    currency: str
    tick_size: float
    lot_size: float
    base_price: float
    price_limit_pct: float    # 値幅制限 / LULD 相当
    exchange_fee_bps: float
    shortable: bool = True


DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "7203.T": InstrumentSpec("7203.T", "トヨタ自動車 (シミュレーション)", "equity", "JPY", 1.0, 100.0, 2_850.0, 0.15, 1.5, True),
    "9984.T": InstrumentSpec("9984.T", "ソフトバンクG (シミュレーション)", "equity", "JPY", 1.0, 100.0, 9_400.0, 0.15, 1.5, True),
    "AAPL": InstrumentSpec("AAPL", "Apple Inc. (シミュレーション)", "equity", "USD", 0.01, 1.0, 235.0, 0.10, 0.8, True),
    "USD/JPY": InstrumentSpec("USD/JPY", "ドル円スポット", "fx", "JPY", 0.005, 1000.0, 154.5, 0.05, 0.2, True),
    "NK225F": InstrumentSpec("NK225F", "日経225先物期近 (シミュレーション)", "futures", "JPY", 10.0, 1.0, 39_500.0, 0.08, 0.5, True),
    "BTC/USDT": InstrumentSpec("BTC/USDT", "ビットコイン現物", "crypto", "USDT", 0.5, 0.001, 92_000.0, 0.20, 4.0, False),
}


@dataclass
class Settings:
    """プラットフォーム全体設定。"""

    app_name: str = "FinExchange AI"
    environment: str = "sandbox"
    live_routing_enabled: bool = False
    base_currency: str = "JPY"
    symbols: List[str] = field(default_factory=lambda: ["7203.T", "9984.T", "NK225F", "AAPL", "USD/JPY"])

    initial_cash: float = 100_000_000.0   # 1億円（機関投資家/証券デスク向け既定値）
    default_slippage_bps: float = 2.0

    # 事前リスク審査 (SEC 15c3-5 / MiFID II 相当)
    fat_finger_collar_pct: float = 0.05       # 基準値から±5%超の指値をブロック
    max_order_notional: float = 15_000_000.0  # 1注文最大想定元本
    max_symbol_exposure_pct: float = 0.30
    max_gross_exposure_pct: float = 0.85
    daily_loss_limit_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    max_risk_per_trade_pct: float = 0.01

    # AIモデル
    min_signal_confidence: float = 0.56
    ml_learning_rate: float = 0.05
    ml_epochs: int = 350
    ml_l2_reg: float = 0.02

    # 監視・コンプライアンス閾値
    return_z_threshold: float = 3.5
    volume_z_threshold: float = 3.5
    cancel_ratio_spoof_threshold: float = 0.85
    spread_bps_threshold: float = 45.0

    # 保存先
    db_path: str = "data/fin_exchange_ai.db"
    output_dir: str = "data/reports"
    model_path: str = "data/fin_model_weights.json"

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> "Settings":
        if env_file:
            _load_dotenv(Path(env_file))
        raw_syms = os.getenv("FIN_SYMBOLS", "7203.T,9984.T,NK225F,AAPL,USD/JPY")
        symbols = [s.strip() for s in raw_syms.split(",") if s.strip()]
        return cls(
            environment=os.getenv("FIN_ENV", "sandbox"),
            live_routing_enabled=_bool("LIVE_ROUTING_ENABLED", False),
            base_currency=os.getenv("BASE_CURRENCY", "JPY"),
            symbols=symbols or ["7203.T", "9984.T", "NK225F"],
            initial_cash=_float("INITIAL_CASH", 100_000_000.0),
            default_slippage_bps=_float("DEFAULT_SLIPPAGE_BPS", 2.0),
            fat_finger_collar_pct=_float("FAT_FINGER_COLLAR_PCT", 0.05),
            max_order_notional=_float("MAX_ORDER_NOTIONAL", 15_000_000.0),
            max_symbol_exposure_pct=_float("MAX_SYMBOL_EXPOSURE_PCT", 0.30),
            max_gross_exposure_pct=_float("MAX_GROSS_EXPOSURE_PCT", 0.85),
            daily_loss_limit_pct=_float("DAILY_LOSS_LIMIT_PCT", 0.03),
            max_drawdown_pct=_float("MAX_DRAWDOWN_PCT", 0.10),
            min_signal_confidence=_float("MIN_SIGNAL_CONFIDENCE", 0.56),
            ml_learning_rate=_float("ML_LEARNING_RATE", 0.05),
            ml_epochs=_int("ML_EPOCHS", 350),
            ml_l2_reg=_float("ML_L2_REG", 0.02),
            db_path=os.getenv("DB_PATH", "data/fin_exchange_ai.db"),
            output_dir=os.getenv("OUTPUT_DIR", "data/reports"),
            model_path=os.getenv("MODEL_PATH", "data/fin_model_weights.json"),
        )
