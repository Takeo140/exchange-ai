# CryptoExchange AI v2.0.0

暗号資産取引所向けの統合AIシステム（**v2.0 Enterprise Edition**）。外部APIキーや重量級MLライブラリ不要で、`numpy` / `pandas` / `fastapi` / `uvicorn` のみで動作します。

## v2.0 主な強化点

- **3モデルアンサンブルAI (`ai_engine.py`)**: 純NumPy実装の **L2ロジスティック回帰 + 1隠れ層MLPニューラルネット + ガウシアンNB** を統合し、JSON保存・読込と **特徴量寄与度（SHAP近似）** による判断根拠出力に対応
- **暗号資産特化の異常検知 (`anomaly_detector.py`)**: 価格急変・出来高急増・板偏り・ウォッシュトレードに加え、**資金調達率（Funding Rate）異常** と **取引所間価格乖離（裁定/オラクル異常）** を検知
- **高度リスク管理 (`risk_manager.py`)**: **VaR(95%/99%)・CVaR(期待ショートフォール)**、信頼度スケーリング＋相関ペナルティ付きロット算出、日次損失制限・最大DDキルスイッチ
- **ウォークフォワード＆モンテカルロ検証 (`backtest.py`)**: 定期再学習バックテスト、Buy&Hold比較（Alpha算出）、ブートストラップ・モンテカルロ・ストレステスト（5/50/95パーセンタイル）
- **FastAPI v2.0 & Webダッシュボード (`api/server.py`, `static/index.html`)**: `/api/v1/explain/latest`, `/api/v1/risk/metrics`, `/api/v1/backtest`（ストレス検証同梱）

## クイックスタート

```bash
python3 -m pip install -r requirements.txt
cp .env.example .env

python3 -m unittest discover -s tests -v
python3 main.py backtest --symbol BTC/USDT --bars 600
python3 main.py serve --host 127.0.0.1 --port 8000
```

## 免責
本ソフトウェアは研究開発・サンドボックス検証用であり、投資助言ではありません。実取引所接続は既定でロック済み（`LIVE_TRADING_ENABLED=false`）です。
