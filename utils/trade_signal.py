"""
Generates BUY / SELL / HOLD signals from predicted price + sentiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class TradeSignal:
    symbol: str
    signal: str           # BUY | SELL | HOLD
    confidence: float     # 0-1
    current_price: float
    predicted_price: float
    expected_return_pct: float
    sentiment_score: float
    sentiment_label: str
    reasoning: str


def generate_signal(
    symbol: str,
    current_price: float,
    predicted_price: float,
    sentiment_score: float,
    sentiment_label: str,
    sentiment_weight: float = 0.2,
    buy_threshold_pct: float = 1.5,
    sell_threshold_pct: float = -1.5,
) -> TradeSignal:
    """
    Combines LSTM price prediction with sentiment to produce a trade signal.

    Logic:
      adjusted_return = (1 - w) * price_return + w * sentiment_score * scale
    """
    price_return_pct = ((predicted_price - current_price) / current_price) * 100

    # Map sentiment [-1,+1] → approximate % nudge in same magnitude as returns
    sentiment_nudge = sentiment_score * 2.0  # max ±2 %

    adjusted_return = (
        (1 - sentiment_weight) * price_return_pct
        + sentiment_weight * sentiment_nudge
    )

    # Confidence: higher when price signal and sentiment agree
    raw_conf = min(abs(adjusted_return) / 5.0, 1.0)
    if (price_return_pct > 0 and sentiment_score > 0) or (
        price_return_pct < 0 and sentiment_score < 0
    ):
        confidence = min(raw_conf * 1.2, 1.0)
    else:
        confidence = raw_conf * 0.8

    if adjusted_return >= buy_threshold_pct:
        signal = "BUY"
        reasoning = (
            f"Predicted {price_return_pct:+.2f}% price rise with "
            f"{sentiment_label} sentiment ({sentiment_score:+.3f}). "
            f"Adjusted expected return: {adjusted_return:+.2f}%."
        )
    elif adjusted_return <= sell_threshold_pct:
        signal = "SELL"
        reasoning = (
            f"Predicted {price_return_pct:+.2f}% price drop with "
            f"{sentiment_label} sentiment ({sentiment_score:+.3f}). "
            f"Adjusted expected return: {adjusted_return:+.2f}%."
        )
    else:
        signal = "HOLD"
        reasoning = (
            f"Adjusted return of {adjusted_return:+.2f}% is within neutral range. "
            f"Sentiment is {sentiment_label} ({sentiment_score:+.3f})."
        )

    return TradeSignal(
        symbol=symbol,
        signal=signal,
        confidence=round(confidence, 4),
        current_price=round(current_price, 2),
        predicted_price=round(predicted_price, 2),
        expected_return_pct=round(adjusted_return, 4),
        sentiment_score=sentiment_score,
        sentiment_label=sentiment_label,
        reasoning=reasoning,
    )
