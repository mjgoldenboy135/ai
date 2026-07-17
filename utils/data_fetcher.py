"""
Fetches OHLCV + technical indicator data for NSE symbols via yfinance,
with a deterministic synthetic fallback (demo mode) for offline environments.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger

# DATA_SOURCE: "auto" (yahoo, fall back to demo), "yahoo" (strict), "demo"
DATA_SOURCE = os.environ.get("DATA_SOURCE", "auto").lower()

# Reference prices for realistic demo data (approx NSE levels)
_DEMO_BASE_PRICES = {
    "RELIANCE.NS": 2900, "TCS.NS": 3900, "INFY.NS": 1550,
    "HDFCBANK.NS": 1650, "ICICIBANK.NS": 1200, "SBIN.NS": 830,
    "WIPRO.NS": 480, "TATAMOTORS.NS": 950, "BAJFINANCE.NS": 7100,
}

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


def _period_to_days(period: str) -> int:
    period = period.strip().lower()
    if period.endswith("y"):
        return int(float(period[:-1]) * 365)
    if period.endswith("mo"):
        return int(float(period[:-2]) * 30)
    if period.endswith("d"):
        return int(period[:-1])
    return 730


def generate_demo_data(symbol: str, period: str = "2y") -> pd.DataFrame:
    """
    Deterministic geometric-Brownian-motion OHLCV series for demo mode.
    Seeded per symbol so the same symbol always yields the same history.
    """
    days = _period_to_days(period)
    seed = int(hashlib.sha256(symbol.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    base = _DEMO_BASE_PRICES.get(symbol, 500 + seed % 3000)
    n = int(days * 5 / 7)  # trading days only

    # GBM with mild drift + a slow sine cycle for realistic trends
    drift = rng.uniform(0.0001, 0.0005)
    vol = rng.uniform(0.012, 0.022)
    returns = rng.normal(drift, vol, n)
    cycle = 0.001 * np.sin(np.arange(n) * 2 * np.pi / rng.integers(90, 200))
    close = base * np.exp(np.cumsum(returns + cycle))
    # Anchor the series so it ends near the base reference price
    close = close * (base / close[-1])

    intraday = rng.uniform(0.004, 0.015, n)
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume = rng.integers(1_000_000, 20_000_000, n).astype(float)

    end = pd.Timestamp(datetime.utcnow().date())
    index = pd.bdate_range(end=end, periods=n)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )
    return df


def get_active_data_source() -> str:
    return DATA_SOURCE


def fetch_stock_data(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download and enrich OHLCV data for a single NSE symbol.
    Falls back to deterministic demo data when Yahoo is unreachable
    (DATA_SOURCE=auto) or when DATA_SOURCE=demo.
    The returned DataFrame carries df.attrs["data_source"].
    """
    raw = None
    source = "yahoo"

    if DATA_SOURCE != "demo":
        try:
            ticker = yf.Ticker(symbol)
            raw = ticker.history(period=period, interval=interval)
            if raw.empty:
                raise ValueError(f"No data returned for {symbol}")
            raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
        except Exception as e:
            if DATA_SOURCE == "yahoo":
                raise
            logger.warning(f"Yahoo fetch failed for {symbol} ({e}); using demo data")
            raw = None

    if raw is None:
        raw = generate_demo_data(symbol, period)
        source = "demo"

    df = _add_technical_indicators(raw)
    df.attrs["data_source"] = source
    logger.info(f"Fetched {len(df)} rows for {symbol} (source={source})")
    return df


async def fetch_stock_data_async(
    symbol: str,
    period: str = "2y",
    interval: str = "1d",
) -> pd.DataFrame:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, fetch_stock_data, symbol, period, interval)


def get_latest_price(symbol: str) -> dict:
    """Return the most recent OHLCV bar for a symbol (with demo fallback)."""
    hist = None
    source = "yahoo"

    if DATA_SOURCE != "demo":
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period="2d", interval="1d")
            if hist.empty:
                raise ValueError(f"No data for {symbol}")
        except Exception as e:
            if DATA_SOURCE == "yahoo":
                raise
            logger.warning(f"Yahoo price fetch failed for {symbol} ({e}); using demo data")
            hist = None

    if hist is None:
        hist = generate_demo_data(symbol, period="10d")
        source = "demo"

    latest = hist.iloc[-1]
    return {
        "symbol": symbol,
        "date": str(hist.index[-1].date()),
        "open": round(float(latest["Open"]), 2),
        "high": round(float(latest["High"]), 2),
        "low": round(float(latest["Low"]), 2),
        "close": round(float(latest["Close"]), 2),
        "volume": int(latest["Volume"]),
        "data_source": source,
    }
