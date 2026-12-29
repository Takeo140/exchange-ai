# FinExchange AI v2.0.0

証券・株式・先物・FX・暗号資産の **金融取引所向け統合AIプラットフォーム（v2.0 Institutional Edition）**。外部APIキーや重量級MLライブラリ不要で動作します。

## v2.0 主な強化点

- **アンサンブルAI＋判断根拠 (`ai_engine.py`)**: 純NumPyの **L2ロジスティック回帰 + 1隠れ層MLPニューラルネット**、特徴量寄与度（SHAP近似）
- **最適執行 TWAP / U字型VWAP (`ai_engine.py`)**: 東証・NYSEの寄り引け集中を模したU字型VWAPスケジュール、Almgren-Chriss近似の一時＋恒久市場インパクト推計
- **FIFO板＋板寄せ＋一括取消 (`orderbook.py`)**: LIMIT/MARKET/IOC/FOK、自己約定防止（SMP）、**Call Auction（板寄せ均衡価格計算）**、`mass_cancel_client`
- **FIX 4.4 強化 (`fix_protocol.py`)**: `35=D` / `35=8` / **`35=F (OrderCancelRequest)`**、Tag 10 チェックサム検証
- **市場監視AI v2.0 (`surveillance.py`)**: LULD/値幅制限、スプーフィング、仮装売買に加え、**モメンタム・イグニッション** と **引け値操作（Mark-the-Close）** を検知
- **ストレスシナリオ審査 (`risk_controls.py`)**: SEC 15c3-5 / MiFID II 相当のファットフィンガー審査・95% VaR/ESに加え、フラッシュクラッシュ等のショック試算 API
- **改ざん検知付き監査ログ (`storage.py`)**: SHA-256 ハッシュチェーン＋全件整合性検証 API
- **FastAPI v2.0 (`api/server.py`)**: `/api/v1/auction/solve/{symbol}`, `/api/v1/execution/vwap`, `/api/v1/fix/cancel`, `/api/v1/risk/stress-test`, `/api/v1/explain/latest`

## クイックスタート

```bash
python3 -m pip install -r requirements.txt
cp .env.example .env

python3 -m unittest discover -s tests -v
python3 main.py backtest --symbol 7203.T --bars 500
python3 main.py serve --host 127.0.0.1 --port 8000
```

## 免責
本システムは研究開発・プロトタイプ・サンドボックス検証用であり、投資助言ではありません。本番接続時は所定の認証・システム審査・コンプライアンス基準を満たしてください。
