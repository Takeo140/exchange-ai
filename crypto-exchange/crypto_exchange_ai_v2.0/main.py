"""CryptoExchange AI CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json

from crypto_exchange_ai.ai_engine import AIEngine
from crypto_exchange_ai.anomaly_detector import AnomalyDetector
from crypto_exchange_ai.backtest import run_backtest
from crypto_exchange_ai.config import Settings
from crypto_exchange_ai.features import compute_features
from crypto_exchange_ai.market_data import generate_synthetic_market_data, load_ohlcv_csv


def cmd_backtest(args: argparse.Namespace, settings: Settings) -> None:
    if args.csv:
        df = load_ohlcv_csv(args.csv, symbol=args.symbol)
    else:
        df = generate_synthetic_market_data(symbol=args.symbol, bars=args.bars, seed=args.seed)
    summary, _, anomalies = run_backtest(
        df,
        settings,
        train_ratio=args.train_ratio,
        export_dir=settings.output_dir,
    )
    print(json.dumps(summary.to_dict(), indent=2, ensure_ascii=False))
    print(f"\nレポート出力先: {settings.output_dir} (異常検知: {len(anomalies)} 件)")


def cmd_train(args: argparse.Namespace, settings: Settings) -> None:
    df = load_ohlcv_csv(args.csv, symbol=args.symbol) if args.csv else generate_synthetic_market_data(
        symbol=args.symbol, bars=args.bars, seed=args.seed
    )
    feat = compute_features(df)
    ai = AIEngine(settings)
    metrics = ai.train(feat)
    ai.model.save(settings.model_path)
    print(json.dumps({"model_path": settings.model_path, **metrics}, indent=2, ensure_ascii=False))


def cmd_scan_anomalies(args: argparse.Namespace, settings: Settings) -> None:
    df = generate_synthetic_market_data(symbol=args.symbol, bars=args.bars, seed=args.seed, inject_anomalies=True)
    feat = compute_features(df)
    detector = AnomalyDetector(settings)
    alerts = detector.scan_dataframe(feat)
    sample_trades = [
        {"timestamp": "2026-06-01T00:00:00Z", "symbol": args.symbol, "buyer_id": "U-101", "seller_id": "U-101", "quantity": 1.2, "price": 90000.0}
    ]
    alerts.extend(detector.detect_wash_trades(sample_trades))
    print(json.dumps([a.to_dict() for a in alerts[:20]], indent=2, ensure_ascii=False))
    print(f"\n検出合計: {len(alerts)} 件")


def cmd_serve(args: argparse.Namespace, _settings: Settings) -> None:
    import uvicorn

    uvicorn.run("api.server:app", host=args.host, port=args.port, reload=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="CryptoExchange AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bt = sub.add_parser("backtest", help="バックテストを実行")
    p_bt.add_argument("--symbol", default="BTC/USDT")
    p_bt.add_argument("--bars", type=int, default=600)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.add_argument("--train-ratio", type=float, default=0.45)
    p_bt.add_argument("--csv", default="")

    p_tr = sub.add_parser("train", help="MLシグナルモデルを学習・保存")
    p_tr.add_argument("--symbol", default="BTC/USDT")
    p_tr.add_argument("--bars", type=int, default=600)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--csv", default="")

    p_an = sub.add_parser("scan-anomalies", help="異常検知スキャンを実行")
    p_an.add_argument("--symbol", default="BTC/USDT")
    p_an.add_argument("--bars", type=int, default=500)
    p_an.add_argument("--seed", type=int, default=42)

    p_sv = sub.add_parser("serve", help="FastAPI サーバーとダッシュボードを起動")
    p_sv.add_argument("--host", default="127.0.0.1")
    p_sv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    settings = Settings.from_env()

    if args.command == "backtest":
        cmd_backtest(args, settings)
    elif args.command == "train":
        cmd_train(args, settings)
    elif args.command == "scan-anomalies":
        cmd_scan_anomalies(args, settings)
    elif args.command == "serve":
        cmd_serve(args, settings)


if __name__ == "__main__":
    main()
