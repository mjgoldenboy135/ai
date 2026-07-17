"""Market overview and sentiment endpoints."""
import asyncio
from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from loguru import logger

from app.config import settings
from app.model_registry import list_available
from app.schemas import HistoryResponse, MarketOverviewResponse, SentimentResponse
from app.services import predict_symbol
from utils.data_fetcher import fetch_stock_data_async, get_latest_price
from utils.sentiment_analyzer import get_sentiment_score

router = APIRouter(prefix="/market", tags=["Market"])


@router.get("/overview", response_model=MarketOverviewResponse)
async def market_overview():
    """
    Returns trade signals for all trained models simultaneously.
    """
    available = list_available()
    if not available:
        raise HTTPException(
            status_code=404,
            detail="No trained models found. Train at least one model first.",
        )

    async def _safe_predict(sym: str):
        try:
            res = await predict_symbol(sym, horizon_days=5, include_sentiment=True)
            return {
                "symbol": sym,
                "current_price": res.current_price,
                "signal": res.signal.signal,
                "confidence": res.signal.confidence,
                "expected_return_pct": res.signal.expected_return_pct,
                "sentiment": res.sentiment.score if res.sentiment else 0,
            }
        except Exception as e:
            logger.warning(f"Overview prediction failed for {sym}: {e}")
            return {"symbol": sym, "error": str(e)}

    signals = await asyncio.gather(*[_safe_predict(s) for s in available])

    return MarketOverviewResponse(
        timestamp=datetime.utcnow().isoformat() + "Z",
        signals=list(signals),
    )


@router.get("/sentiment/{symbol}", response_model=SentimentResponse)
async def sentiment(symbol: str):
    """Fetch real-time sentiment for a single NSE symbol."""
    company = symbol.split(".")[0].upper()
    try:
        result = await get_sentiment_score(
            symbol=symbol.upper(),
            company_name=company,
            twitter_bearer_token=settings.twitter_bearer_token,
            news_api_key=settings.news_api_key,
        )
        return SentimentResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/price/{symbol}")
async def live_price(symbol: str):
    """Return the latest OHLCV bar for a symbol."""
    try:
        loop = asyncio.get_event_loop()
        data = await loop.run_in_executor(None, get_latest_price, symbol.upper())
        return data
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/history/{symbol}", response_model=HistoryResponse)
async def price_history(symbol: str, period: str = Query("6mo")):
    """Historical close prices + volume for charting."""
    try:
        df = await fetch_stock_data_async(symbol.upper(), period=period)
        return HistoryResponse(
            symbol=symbol.upper(),
            dates=[str(d.date()) for d in df.index],
            close=[round(float(v), 2) for v in df["close"]],
            volume=[float(v) for v in df["volume"]],
            data_source=df.attrs.get("data_source", "yahoo"),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/symbols")
async def available_symbols():
    """List all NSE symbols that have a trained model."""
    return {"available_symbols": list_available(), "default_symbols": settings.default_symbols}
