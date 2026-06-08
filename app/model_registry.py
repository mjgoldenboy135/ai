"""
In-memory registry that caches trained LSTMTrainer instances.
Prevents reloading models from disk on every request.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

from loguru import logger

from models.lstm_model import LSTMTrainer


_registry: Dict[str, LSTMTrainer] = {}
_MODEL_DIR = os.environ.get("MODEL_DIR", "saved_models")


def _model_path(symbol: str) -> str:
    safe = symbol.replace(".", "_")
    return os.path.join(_MODEL_DIR, f"{safe}.pt")


def has_model(symbol: str) -> bool:
    return symbol in _registry or os.path.exists(_model_path(symbol))


def get_model(symbol: str) -> Optional[LSTMTrainer]:
    if symbol not in _registry:
        path = _model_path(symbol)
        if not os.path.exists(path):
            return None
        logger.info(f"Loading model for {symbol} from {path}")
        _registry[symbol] = LSTMTrainer.load(path)
    return _registry[symbol]


def register_model(symbol: str, trainer: LSTMTrainer) -> None:
    _registry[symbol] = trainer
    path = _model_path(symbol)
    trainer.save(path)
    logger.info(f"Model for {symbol} saved to {path}")


def list_available() -> list[str]:
    on_disk = [
        f.replace("_", ".").replace(".pt", "")
        for f in os.listdir(_MODEL_DIR)
        if f.endswith(".pt")
    ] if os.path.isdir(_MODEL_DIR) else []
    in_mem = list(_registry.keys())
    return sorted(set(on_disk + in_mem))
