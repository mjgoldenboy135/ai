from fastapi import APIRouter, BackgroundTasks, HTTPException, Query
from loguru import logger

from app.schemas import PredictionRequest, PredictionResponse
from app.services import predict_symbol

router = APIRouter(prefix="/predict", tags=["Prediction"])


@router.post("/", response_model=PredictionResponse, summary="Predict stock price & trade signal")
async def predict(req: PredictionRequest):
    """
    Run LSTM prediction for an NSE symbol and return:
    - Multi-day price forecast
    - Sentiment analysis (Twitter + News)
    - BUY / SELL / HOLD trade signal with confidence
    """
    try:
        result = await predict_symbol(
            symbol=req.symbol,
            horizon_days=req.horizon_days,
            include_sentiment=req.include_sentiment,
        )
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Prediction error for {req.symbol}")
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


@router.get("/{symbol}", response_model=PredictionResponse, summary="Quick GET prediction")
async def predict_get(
    symbol: str,
    horizon_days: int = Query(5, ge=1, le=30),
    include_sentiment: bool = Query(True),
):
    try:
        return await predict_symbol(
            symbol=symbol.upper(),
            horizon_days=horizon_days,
            include_sentiment=include_sentiment,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Prediction error for {symbol}")
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")
