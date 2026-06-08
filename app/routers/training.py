import asyncio

from fastapi import APIRouter, BackgroundTasks, HTTPException
from loguru import logger

from app.schemas import TrainRequest, TrainResponse
from app.services import train_symbol

router = APIRouter(prefix="/train", tags=["Training"])

_tasks: dict[str, str] = {}  # symbol → "running" | "done" | "error"


@router.post("/", response_model=TrainResponse, summary="Train LSTM model for a symbol")
async def train(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Downloads historical data from Yahoo Finance and trains an LSTM model.
    Blocking endpoint — returns when training is complete.
    For large epoch counts, prefer the /train/async endpoint.
    """
    try:
        result = await train_symbol(
            symbol=req.symbol,
            period=req.period,
            epochs=req.epochs,
            seq_len=req.sequence_length,
        )
        return result
    except Exception as e:
        logger.exception(f"Training failed for {req.symbol}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/async", summary="Start async training (fire-and-forget)")
async def train_async(req: TrainRequest, background_tasks: BackgroundTasks):
    """
    Starts model training in the background.
    Poll /train/status/{symbol} to check progress.
    """
    _tasks[req.symbol] = "running"

    async def _bg():
        try:
            await train_symbol(
                symbol=req.symbol,
                period=req.period,
                epochs=req.epochs,
                seq_len=req.sequence_length,
            )
            _tasks[req.symbol] = "done"
        except Exception as e:
            logger.error(f"Async training error for {req.symbol}: {e}")
            _tasks[req.symbol] = f"error: {e}"

    background_tasks.add_task(_bg)
    return {"message": f"Training started for {req.symbol}", "status": "running"}


@router.get("/status/{symbol}", summary="Check async training status")
async def training_status(symbol: str):
    status = _tasks.get(symbol, "not_started")
    return {"symbol": symbol, "status": status}
