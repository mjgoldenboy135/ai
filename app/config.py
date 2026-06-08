from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    app_name: str = "NSE LSTM Sentiment API"
    app_version: str = "1.0.0"
    debug: bool = False

    # Redis
    redis_url: str = "redis://localhost:6379"
    cache_ttl_seconds: int = 300

    # Database
    database_url: str = "sqlite+aiosqlite:///./nse_data.db"

    # Model paths
    model_dir: str = "saved_models"
    sequence_length: int = 60
    prediction_horizon: int = 5

    # Twitter / X API (optional)
    twitter_bearer_token: Optional[str] = None
    twitter_api_key: Optional[str] = None
    twitter_api_secret: Optional[str] = None

    # News API (optional)
    news_api_key: Optional[str] = None

    # NSE / Yahoo Finance
    default_symbols: list[str] = [
        "RELIANCE.NS", "TCS.NS", "INFY.NS",
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
        "WIPRO.NS", "TATAMOTORS.NS", "BAJFINANCE.NS",
    ]

    # LSTM hyperparams
    lstm_hidden_size: int = 128
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    training_epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001

    # Sentiment weight in final prediction (0-1)
    sentiment_weight: float = 0.2

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
