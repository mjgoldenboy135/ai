"""
Fetches OHLCV + technical indicator data for NSE symbols via yfinance.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

try:
    import pandas_ta as ta
    HAS_TA = True
except ImportError:
    HAS_TA = False


FEATURE_COLS = [
    "open", "high", "low", "close", "volume",
    "rsi", "macd", "macd_signal", "bb_upper", "bb_lower",
    "ema_20", "ema_50", "atr", "obv_norm",
]


def _add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add RSI, MACD, Bollinger Bands, EMA, ATR, OBV to a OHLCV DataFrame."""
    df = df.copy()
    df.columns = [c.lower() for c in df.columns]

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    if HAS_TA:
        df["rsi"] = ta.rsi(close, length=14)
        macd_df = ta.macd(close, fast=12, slow=26, signal=9)
        if macd_df is not None and not macd_df.empty:
            df["macd"] = macd_df.iloc[:, 0]
            df["macd_signal"] = macd_df.iloc[:, 2]
        else:
            df["macd"] = 0.0
            df["macd_signal"] = 0.0
        bb_df = ta.bbands(close, length=20)
        if bb_df is not None and not bb_df.empty:
            df["bb_upper"] = bb_df.iloc[:, 2]
            df["bb_lower"] = bb_df.iloc[:, 0]
        else:
            df["bb_upper"] = close
            df["bb_lower"] = close
        df["ema_20"] = ta.ema(close, length=20)
        df["ema_50"] = ta.ema(close, length=50)
        df["atr"] = ta.atr(high, low, close, length=14)
        df["obv_norm"] = ta.obv(close, volume) / 1e6
    else:
        # Fallback: manual calculations
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        df["rsi"] = 100 - (100 / (1 + rs))

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

        sma = close.rolling(20).mean()
        std = close.rolling(20).std()
        df["bb_upper"] = sma + 2 * std
        df["bb_lower"] = sma - 2 * std

        df["ema_20"] = close.ewm(span=20, adjust=False).mean()
        df["ema_50"] = close.ewm(span=50, adjust=False).mean()

        tr = pd.concat(
            [
                high - low,
                (high - close.shift()).abs(),
                (low - close.shift()).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["atr"] = tr.rolling(14).mean()

        obv = (np.sign(close.diff()) * volume).fillna(0).cumsum()
        df["obv_norm"] = obv / 1e6

    return df.dropna()


def fetch_stock_data(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Download and enrich OHLCV data for a single NSE symbol."""
    ticker = yf.Ticker(symbol)
    raw = ticker.history(period=period, interval=interval)
    if raw.empty:
        raise ValueError(f"No data returned for {symbol}")

    raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = _add_technical_indicators(raw)
    logger.info(f"Fetched {len(df)} rows for {symbol}")
    return df


async def fetch_stock_data_async(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, fetch_stock_data, symbol, period, interval)


def get_latest_price(symbol: str) -> dict:
    """Return the most recent OHLCV bar for a symbol."""
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period="2d", interval="1d")
    if hist.empty:
        raise ValueError(f"No data for {symbol}")
    latest = hist.iloc[-1]
    return {
        "symbol": symbol,
        "date": str(hist.index[-1].date()),
        "open": round(float(latest["Open"]), 2),
        "high": round(float(latest["High"]), 2),
        "low": round(float(latest["Low"]), 2),
        "close": round(float(latest["Close"]), 2),
        "volume": int(latest["Volume"]),
    }
