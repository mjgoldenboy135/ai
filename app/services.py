"""
Business logic layer — orchestrates data fetching, model inference, and signals.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

import numpy as np
from loguru import logger
from torch.utils.data import DataLoader

from app.config import settings
from app.model_registry import get_model, has_model, register_model
from app.schemas import (
    PredictionResponse,
    SentimentResponse,
    TradeSignalResponse,
    TrainResponse,
)
from models.lstm_model import LSTMTrainer, StockDataset
from utils.data_fetcher import fetch_stock_data_async, get_latest_price
from utils.preprocessor import (
    ALL_FEATURE_COLS,
    build_feature_matrix,
    fit_scaler,
    inverse_scale_close,
    load_scaler,
    make_sequences,
    scale_features,
    train_val_split,
)
from utils.sentiment_analyzer import get_sentiment_score
from utils.trade_signal import generate_signal

_SCALER_DIR = os.environ.get("MODEL_DIR", "saved_models")


def _scaler_path(symbol: str) -> str:
    safe = symbol.replace(".", "_")
    return os.path.join(_SCALER_DIR, f"{safe}_scaler.pkl")


# ── Training service ──────────────────────────────────────────

async def train_symbol(
    symbol: str,
    period: str = "2y",
    epochs: int = 50,
    seq_len: int = 60,
) -> TrainResponse:
    logger.info(f"Training start: {symbol}")

    df = await fetch_stock_data_async(symbol, period=period)
    feat_df = build_feature_matrix(df)

    scaler = fit_scaler(feat_df, path=_scaler_path(symbol))
    scaled = scale_features(feat_df, scaler)

    close_idx = ALL_FEATURE_COLS.index("close")
    targets = scaled[:, close_idx]

    X, y = make_sequences(scaled, targets, seq_len)
    X_tr, y_tr, X_val, y_val = train_val_split(X, y, val_ratio=0.1)

    tr_ds = StockDataset.__new__(StockDataset)
    import torch
    tr_ds.X = torch.FloatTensor(X_tr)
    tr_ds.y = torch.FloatTensor(y_tr)

    val_ds = StockDataset.__new__(StockDataset)
    val_ds.X = torch.FloatTensor(X_val)
    val_ds.y = torch.FloatTensor(y_val)

    tr_loader = DataLoader(tr_ds, batch_size=settings.batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=settings.batch_size, shuffle=False)

    trainer = LSTMTrainer(
        input_size=len(ALL_FEATURE_COLS),
        hidden_size=settings.lstm_hidden_size,
        num_layers=settings.lstm_num_layers,
        dropout=settings.lstm_dropout,
        lr=settings.learning_rate,
    )
    history = trainer.train(tr_loader, val_loader, epochs=epochs)

    register_model(symbol, trainer)

    return TrainResponse(
        symbol=symbol,
        status="success",
        train_loss=round(history["train_loss"][-1], 6),
        val_loss=round(history["val_loss"][-1], 6),
        model_path=_scaler_path(symbol).replace("_scaler.pkl", ".pt"),
        trained_at=datetime.utcnow().isoformat() + "Z",
    )


# ── Prediction service ────────────────────────────────────────

async def predict_symbol(
    symbol: str,
    horizon_days: int = 5,
    include_sentiment: bool = True,
) -> PredictionResponse:

    trainer = get_model(symbol)
    if trainer is None:
        raise ValueError(f"No trained model found for {symbol}. Train first via POST /train.")

    scaler_path = _scaler_path(symbol)
    if not os.path.exists(scaler_path):
        raise ValueError(f"Scaler not found for {symbol}.")
    scaler = load_scaler(scaler_path)

    df = await fetch_stock_data_async(symbol, period="6mo")
    latest_price_info = get_latest_price(symbol)
    current_price = latest_price_info["close"]

    sentiment_data = None
    sentiment_score = 0.0
    sentiment_label = "neutral"

    if include_sentiment:
        company = symbol.split(".")[0]
        raw = await get_sentiment_score(
            symbol=symbol,
            company_name=company,
            twitter_bearer_token=settings.twitter_bearer_token,
            news_api_key=settings.news_api_key,
        )
        sentiment_score = raw["score"]
        sentiment_label = raw["label"]
        sentiment_data = SentimentResponse(**raw)

    feat_df = build_feature_matrix(df)
    feat_df["sentiment"] = sentiment_score
    scaled = scale_features(feat_df, scaler)

    seq_len = settings.sequence_length
    if len(scaled) < seq_len:
        raise ValueError(f"Not enough data for {symbol} (need {seq_len} rows).")

    window = scaled[-seq_len:]
    close_idx = ALL_FEATURE_COLS.index("close")

    predicted_prices = []
    for _ in range(horizon_days):
        import torch
        x = torch.FloatTensor(window).unsqueeze(0)
        pred_scaled = trainer.model(x).item()
        pred_price = inverse_scale_close(pred_scaled, scaler)
        predicted_prices.append(round(pred_price, 2))

        # Roll window forward
        new_row = window[-1].copy()
        new_row[close_idx] = pred_scaled
        window = np.vstack([window[1:], new_row])

    trade = generate_signal(
        symbol=symbol,
        current_price=current_price,
        predicted_price=predicted_prices[-1],
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        sentiment_weight=settings.sentiment_weight,
    )

    return PredictionResponse(
        symbol=symbol,
        current_price=current_price,
        predicted_prices=predicted_prices,
        horizon_days=horizon_days,
        data_source=df.attrs.get("data_source", "yahoo"),
        sentiment=sentiment_data,
        signal=TradeSignalResponse(
            signal=trade.signal,
            confidence=trade.confidence,
            expected_return_pct=trade.expected_return_pct,
            reasoning=trade.reasoning,
        ),
        model_version="1.0.0",
        timestamp=datetime.utcnow().isoformat() + "Z",
    )
