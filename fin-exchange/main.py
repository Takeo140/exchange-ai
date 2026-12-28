"""FinExchange AI CLI エントリポイント。"""

from __future__ import annotations

import argparse
import json

from fin_exchange_ai.ai_engine import ExecutionPlanner
from fin_exchange_ai.backtest import run_backtest
from fin_exchange_ai.config import Settings
from fin_exchange_ai.features import compute_features
from fin_exchange_ai.market_data import generate_market_data, load_market_csv
from fin_exchange_ai.surveillance import MarketSurveillanceAI


def main() -> None:
    parser = argparse.ArgumentParser(description="FinExchange AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bt = sub.add_parser("backtest", help="マルチアセットバックテストを実行")
    p_bt.add_argument("--symbol", default="7203.T")
    p_bt.add_argument("--bars", type=int, default=500)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.add_argument("--csv", default="")

    p_sv = sub.add_parser("surveillance", help="市場監視・不正検知スキャン")
    p_sv.add_argument("--symbol", default="7203.T")
    p_sv.add_argument("--bars", type=int, default=400)
    p_sv.add_argument("--seed", type=int, default=42)

    p_tw = sub.add_parser("twap", help="TWAP最適執行スケジュールを生成")
    p_tw.add_argument("--symbol", default="7203.T")
    p_tw.add_argument("--side", default="BUY", choices=["BUY", "SELL"])
    p_tw.add_argument("--qty", type=float, default=10000.0)
    p_tw.add_argument("--duration", type=int, default=60)
    p_tw.add_argument("--slices", type=int, default=6)

    p_api = sub.add_parser("serve", help="FastAPIサーバーとダッシュボードを起動")
    p_api.add_argument("--host", default="127.0.0.1")
    p_api.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    settings = Settings.from_env()

    if args.command == "backtest":
        df = load_market_csv(args.csv, args.symbol) if args.csv else generate_market_data(args.symbol, args.bars, args.seed)
        report, _, alerts = run_backtest(df, settings, export_dir=settings.output_dir)
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        print(f"\n出力先: {settings.output_dir} / 監視アラート: {len(alerts)} 件")
    elif args.command == "surveillance":
        df = generate_market_data(args.symbol, args.bars, args.seed, inject_events=True)
        feat = compute_features(df)
        alerts = MarketSurveillanceAI(settings).scan_dataframe(feat)
        print(json.dumps([a.to_dict() for a in alerts[:15]], indent=2, ensure_ascii=False))
        print(f"\n検出合計: {len(alerts)} 件")
    elif args.command == "twap":
        plan = ExecutionPlanner.plan_twap(args.symbol, args.side, args.qty, args.duration, args.slices)
        print(json.dumps(plan, indent=2, ensure_ascii=False))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("api.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
