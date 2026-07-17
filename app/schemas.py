"""
Pydantic request / response schemas for the FastAPI application.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ── Prediction ──────────────────────────────────────────────

class PredictionRequest(BaseModel):
    symbol: str = Field(..., example="RELIANCE.NS", description="NSE ticker symbol")
    horizon_days: int = Field(5, ge=1, le=30, description="Days ahead to predict")
    include_sentiment: bool = Field(True, description="Include sentiment in prediction")


class PredictionResponse(BaseModel):
    symbol: str
    current_price: float
    predicted_prices: List[float]
    horizon_days: int
    sentiment: Optional[SentimentResponse]
    signal: TradeSignalResponse
    model_version: str
    data_source: str = Field("yahoo", description="yahoo (live) or demo (synthetic)")
    timestamp: str


class HistoryResponse(BaseModel):
    symbol: str
    dates: List[str]
    close: List[float]
    volume: List[float]
    data_source: str


# ── Sentiment ────────────────────────────────────────────────

class SentimentResponse(BaseModel):
    score: float = Field(..., description="Aggregate score in [-1, +1]")
    label: str = Field(..., description="positive / neutral / negative")
    sources: Dict[str, float]
    timestamp: str


# ── Trade Signal ──────────────────────────────────────────────

class TradeSignalResponse(BaseModel):
    signal: str = Field(..., description="BUY | SELL | HOLD")
    confidence: float = Field(..., ge=0, le=1)
    expected_return_pct: float
    reasoning: str


# ── Training ──────────────────────────────────────────────────

class TrainRequest(BaseModel):
    symbol: str = Field(..., example="TCS.NS")
    period: str = Field("2y", description="yfinance period string")
    epochs: int = Field(50, ge=1, le=500)
    sequence_length: int = Field(60, ge=10, le=250)


class TrainResponse(BaseModel):
    symbol: str
    status: str
    train_loss: float
    val_loss: float
    model_path: str
    trained_at: str


# ── Market Overview ───────────────────────────────────────────

class MarketOverviewResponse(BaseModel):
    timestamp: str
    signals: List[dict]


# ── Health ────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: str
