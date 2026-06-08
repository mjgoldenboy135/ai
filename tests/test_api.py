"""Integration tests for FastAPI endpoints."""
import pytest
from httpx import AsyncClient, ASGITransport

from app.main import app


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


@pytest.mark.asyncio
async def test_root_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_symbols_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/market/symbols")
    assert resp.status_code == 200
    data = resp.json()
    assert "default_symbols" in data


@pytest.mark.asyncio
async def test_predict_no_model_returns_400():
    """Prediction without a trained model should return 400."""
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/predict/",
            json={"symbol": "FAKESYMBOL.NS", "horizon_days": 3, "include_sentiment": False},
        )
    assert resp.status_code == 400
