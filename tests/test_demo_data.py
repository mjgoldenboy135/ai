"""Tests for the synthetic demo data provider."""
import numpy as np
import pandas as pd

from utils.data_fetcher import _add_technical_indicators, generate_demo_data


def test_demo_data_deterministic():
    a = generate_demo_data("RELIANCE.NS", period="1y")
    b = generate_demo_data("RELIANCE.NS", period="1y")
    pd.testing.assert_frame_equal(a, b)


def test_demo_data_differs_per_symbol():
    a = generate_demo_data("RELIANCE.NS", period="6mo")
    b = generate_demo_data("TCS.NS", period="6mo")
    assert not np.allclose(a["Close"].values, b["Close"].values)


def test_demo_data_ohlc_consistency():
    df = generate_demo_data("INFY.NS", period="1y")
    assert (df["High"] >= df["Low"]).all()
    assert (df["High"] >= df["Close"]).all()
    assert (df["Low"] <= df["Close"]).all()
    assert (df["Close"] > 0).all()


def test_demo_data_supports_indicators():
    df = generate_demo_data("SBIN.NS", period="1y")
    enriched = _add_technical_indicators(df)
    assert len(enriched) > 100
    for col in ["rsi", "macd", "ema_20", "atr"]:
        assert col in enriched.columns
        assert enriched[col].notna().all()
