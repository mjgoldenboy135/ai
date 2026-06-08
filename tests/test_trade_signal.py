"""Unit tests for trade signal generation."""
import pytest

from utils.trade_signal import generate_signal


def test_buy_signal():
    sig = generate_signal(
        symbol="RELIANCE.NS",
        current_price=2500,
        predicted_price=2600,
        sentiment_score=0.5,
        sentiment_label="positive",
    )
    assert sig.signal == "BUY"
    assert sig.confidence > 0
    assert sig.expected_return_pct > 0


def test_sell_signal():
    sig = generate_signal(
        symbol="INFY.NS",
        current_price=1500,
        predicted_price=1450,
        sentiment_score=-0.6,
        sentiment_label="negative",
    )
    assert sig.signal == "SELL"
    assert sig.expected_return_pct < 0


def test_hold_signal():
    sig = generate_signal(
        symbol="TCS.NS",
        current_price=3000,
        predicted_price=3010,
        sentiment_score=0.0,
        sentiment_label="neutral",
    )
    assert sig.signal == "HOLD"


def test_conflicting_signals_reduce_confidence():
    sig_agree = generate_signal(
        symbol="X.NS", current_price=100, predicted_price=110,
        sentiment_score=0.8, sentiment_label="positive"
    )
    sig_conflict = generate_signal(
        symbol="X.NS", current_price=100, predicted_price=110,
        sentiment_score=-0.8, sentiment_label="negative"
    )
    assert sig_agree.confidence >= sig_conflict.confidence
