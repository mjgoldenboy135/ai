"""
Sentiment analysis pipeline for NSE stocks.
Sources: Twitter/X (via Tweepy), NewsAPI headlines, fallback VADER on mock data.
Returns a single float score in [-1, +1].
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta
from typing import List, Optional

import aiohttp
from loguru import logger
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    import tweepy
    HAS_TWEEPY = True
except ImportError:
    HAS_TWEEPY = False

import os

# FinBERT is opt-in (USE_FINBERT=1): it downloads a ~400MB model on first use,
# which is slow/impossible in offline environments. Loaded lazily, never at import.
_USE_FINBERT = os.environ.get("USE_FINBERT", "0") == "1"
_finbert = None
_finbert_failed = False


def _get_finbert():
    global _finbert, _finbert_failed
    if not _USE_FINBERT or _finbert_failed:
        return None
    if _finbert is None:
        try:
            from transformers import pipeline as hf_pipeline
            _finbert = hf_pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                truncation=True,
                max_length=512,
            )
        except Exception as e:
            logger.warning(f"FinBERT unavailable, using VADER: {e}")
            _finbert_failed = True
            return None
    return _finbert


_vader = SentimentIntensityAnalyzer()

# Label → numeric map for FinBERT
_FINBERT_MAP = {"positive": 1.0, "negative": -1.0, "neutral": 0.0}


def _clean(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    return text.strip()


def _score_texts(texts: List[str]) -> float:
    """Score a list of text snippets; returns mean compound score in [-1,+1]."""
    if not texts:
        return 0.0

    cleaned = [_clean(t) for t in texts if t]
    if not cleaned:
        return 0.0

    finbert = _get_finbert()
    if finbert is not None:
        try:
            results = finbert(cleaned)
            scores = [_FINBERT_MAP.get(r["label"].lower(), 0.0) * r["score"] for r in results]
            return float(sum(scores) / len(scores))
        except Exception as e:
            logger.warning(f"FinBERT failed, falling back to VADER: {e}")

    scores = [_vader.polarity_scores(t)["compound"] for t in cleaned]
    return float(sum(scores) / len(scores))


# ──────────────────────────────────────────────
# Twitter source
# ──────────────────────────────────────────────

def _fetch_tweets(query: str, bearer_token: str, max_results: int = 50) -> List[str]:
    if not HAS_TWEEPY:
        return []
    try:
        client = tweepy.Client(bearer_token=bearer_token, wait_on_rate_limit=False)
        resp = client.search_recent_tweets(
            query=f"{query} lang:en -is:retweet",
            max_results=min(max_results, 100),
            tweet_fields=["text"],
        )
        return [t.text for t in (resp.data or [])]
    except Exception as e:
        logger.warning(f"Twitter fetch failed for '{query}': {e}")
        return []


# ──────────────────────────────────────────────
# NewsAPI source
# ──────────────────────────────────────────────

async def _fetch_news_headlines(
    company: str, api_key: str, days: int = 3
) -> List[str]:
    since = (datetime.utcnow() - timedelta(days=days)).strftime("%Y-%m-%d")
    url = (
        f"https://newsapi.org/v2/everything"
        f"?q={company}+NSE+stock"
        f"&from={since}&language=en&pageSize=30"
        f"&apiKey={api_key}"
    )
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                data = await resp.json()
                articles = data.get("articles", [])
                return [
                    a.get("title", "") + " " + (a.get("description") or "")
                    for a in articles
                ]
    except Exception as e:
        logger.warning(f"NewsAPI fetch failed for '{company}': {e}")
        return []


# ──────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────

async def get_sentiment_score(
    symbol: str,
    company_name: str,
    twitter_bearer_token: Optional[str] = None,
    news_api_key: Optional[str] = None,
) -> dict:
    """
    Aggregate sentiment score for *symbol*.

    Returns:
        {
            "score": float,          # weighted mean in [-1, +1]
            "label": str,            # positive / neutral / negative
            "sources": {...},
            "timestamp": str
        }
    """
    texts: List[str] = []
    source_scores: dict = {}

    # 1. Twitter
    if twitter_bearer_token:
        loop = asyncio.get_event_loop()
        tweets = await loop.run_in_executor(
            None, _fetch_tweets, f"${symbol} OR {company_name}", twitter_bearer_token
        )
        if tweets:
            tw_score = _score_texts(tweets)
            source_scores["twitter"] = round(tw_score, 4)
            texts.extend(tweets)

    # 2. News
    if news_api_key:
        headlines = await _fetch_news_headlines(company_name, news_api_key)
        if headlines:
            news_score = _score_texts(headlines)
            source_scores["news"] = round(news_score, 4)
            texts.extend(headlines)

    # 3. Fallback — VADER on symbol string (returns ~0; placeholder)
    if not texts:
        logger.warning(f"No sentiment sources available for {symbol}; defaulting to 0")
        source_scores["fallback"] = 0.0

    overall = _score_texts(texts) if texts else 0.0

    if overall >= 0.05:
        label = "positive"
    elif overall <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return {
        "score": round(overall, 4),
        "label": label,
        "sources": source_scores,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
