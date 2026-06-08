# NSE LSTM Sentiment API

Real-time NSE stock prediction combining **LSTM time-series forecasting** with **social media sentiment analysis**, served via a scalable **FastAPI** backend.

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

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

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
| `GET` | `/market/symbols` | Available symbols |

## Model Details

- **Architecture:** Multi-layer LSTM (2 layers, 128 hidden) + Scaled Dot-Product Attention → FC head
- **Input features (15):** Open, High, Low, Close, Volume, RSI, MACD, MACD Signal, BB Upper/Lower, EMA-20, EMA-50, ATR, OBV, Sentiment
- **Sentiment model:** FinBERT (ProsusAI/finbert) with VADER fallback
- **Signal logic:** Weighted combination of price return % and sentiment nudge

## Running Tests

```bash
pytest tests/ -v
```
