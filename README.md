# NSE Stock Predictor — LSTM + Sentiment

Full-stack NSE stock prediction site: **LSTM time-series forecasting** + **social media sentiment analysis**, a scalable **FastAPI** backend, and a built-in **web dashboard** (no build step, zero frontend dependencies).

**Open `http://localhost:8000/` for the dashboard** — pick a symbol, click *Train model*, then *Predict*: you get an interactive price chart with the forecast overlay, a BUY/SELL/HOLD signal card with confidence, a sentiment gauge, and a market overview table. Light/dark theme included.

### Data sources & demo mode
- **Live:** Yahoo Finance (`yfinance`) for NSE symbols (`RELIANCE.NS`, `TCS.NS`, …).
- **Demo fallback:** when Yahoo is unreachable (offline/e.g. sandboxed environments), a deterministic synthetic OHLCV feed is used instead so the whole site still works end-to-end. Every API response and the dashboard header **clearly label** which source was used (`data_source: "yahoo" | "demo"`).
- Control via `DATA_SOURCE` env var: `auto` (default), `yahoo` (strict, no fallback), `demo`.
- Sentiment: VADER by default; set `USE_FINBERT=1` to enable FinBERT (downloads ~400MB model on first use). Twitter/X and NewsAPI keys are optional — without them sentiment is neutral.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    FastAPI Application                   │
│                                                         │
│  POST /predict/   →  LSTM Forecast + Sentiment Score    │
│  POST /train/     →  Train model for any NSE symbol     │
│  GET  /market/overview  →  All signals at once          │
│  GET  /market/sentiment/{symbol}  →  Raw sentiment      │
│  GET  /market/price/{symbol}      →  Live price         │
└──────────────┬──────────────────────────────────────────┘
               │
   ┌───────────▼────────────┐   ┌─────────────────────┐
   │  LSTM + Attention Model │   │ Sentiment Pipeline  │
   │  (PyTorch, CPU/GPU)     │   │ FinBERT / VADER     │
   │  Technical Indicators:  │   │ Sources:            │
   │  RSI, MACD, BB, EMA,    │   │ • Twitter/X API     │
   │  ATR, OBV               │   │ • NewsAPI           │
   └───────────┬─────────────┘   └─────────┬───────────┘
               │                           │
               └─────────┬─────────────────┘
                         │
              ┌──────────▼──────────┐
              │  Trade Signal Engine │
              │  BUY / SELL / HOLD   │
              │  + Confidence Score  │
              └──────────────────────┘
```

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env — add Twitter/NewsAPI keys (optional, improves sentiment)
```

### 3. Run the API
```bash
uvicorn app.main:app --reload --port 8000
```

Visit **http://localhost:8000/** for the dashboard, or **/docs** for the Swagger UI.

### 4. Train a model
```bash
curl -X POST http://localhost:8000/train/ \
  -H "Content-Type: application/json" \
  -d '{"symbol": "RELIANCE.NS", "period": "2y", "epochs": 50}'
```

### 5. Get a trade signal
```bash
curl -X POST http://localhost:8000/predict/ \
  -H "Content-Type: application/json" \
  -d '{"symbol": "RELIANCE.NS", "horizon_days": 5, "include_sentiment": true}'
```

**Example response:**
```json
{
  "symbol": "RELIANCE.NS",
  "current_price": 2850.40,
  "predicted_prices": [2862.1, 2875.3, 2881.0, 2888.5, 2895.2],
  "horizon_days": 5,
  "sentiment": {
    "score": 0.312,
    "label": "positive",
    "sources": {"twitter": 0.28, "news": 0.35},
    "timestamp": "2026-06-08T10:00:00Z"
  },
  "signal": {
    "signal": "BUY",
    "confidence": 0.74,
    "expected_return_pct": 1.74,
    "reasoning": "Predicted +1.57% price rise with positive sentiment (+0.312). Adjusted expected return: +1.74%."
  },
  "model_version": "1.0.0",
  "timestamp": "2026-06-08T10:00:01Z"
}
```

## Docker

```bash
cd docker
docker compose up --build
```

## Cloud Deployment

### Google Cloud Run
```bash
export GCP_PROJECT_ID=your-project
bash deploy/gcp_cloudrun.sh
```

### Render.com
Push to GitHub → connect repo → use `deploy/render.yaml`.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/train/` | Train LSTM for a symbol |
| `POST` | `/train/async` | Background training |
| `GET` | `/train/status/{symbol}` | Training status |
| `POST` | `/predict/` | Predict + trade signal |
| `GET` | `/predict/{symbol}` | Quick GET predict |
| `GET` | `/market/overview` | All symbols overview |
| `GET` | `/market/sentiment/{symbol}` | Sentiment only |
| `GET` | `/market/price/{symbol}` | Live price |
| `GET` | `/market/history/{symbol}` | Close/volume history for charts |
| `GET` | `/market/symbols` | Available symbols |
| `GET` | `/` | Web dashboard |

## Model Details

- **Architecture:** Multi-layer LSTM (2 layers, 128 hidden) + Scaled Dot-Product Attention → FC head
- **Input features (15):** Open, High, Low, Close, Volume, RSI, MACD, MACD Signal, BB Upper/Lower, EMA-20, EMA-50, ATR, OBV, Sentiment
- **Sentiment model:** FinBERT (ProsusAI/finbert) with VADER fallback
- **Signal logic:** Weighted combination of price return % and sentiment nudge

## Running Tests

```bash
pytest tests/ -v
```
