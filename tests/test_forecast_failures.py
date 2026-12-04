"""Публичные ошибки не раскрывают внутренние данные; POST освобождает блокировку."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from src.services import brief, daily_forecasts
from src.services.brief_budget import BriefBusyError


@pytest.mark.parametrize(
    "error,status",
    [
        (BriefBusyError(3), 429),
        (brief.BriefConfigurationError(), 503),
        (TimeoutError(), 504),
        (ValueError("internal detail"), 502),
    ],
)
async def test_brief_failure_statuses_are_bounded_and_do_not_leak_details(
    client, application, monkeypatch, error, status
):
    settings = application.state.settings
    application.state.settings = settings.model_copy(
        update={
            "brief_llm_api_key": type(settings.brief_llm_api_key)("test-key"),
        }
    )
    monkeypatch.setattr(brief, "generate", AsyncMock(side_effect=error))
    response = await client.post("/api/v1/market-brief", json={"question": "Rates?"})
    assert response.status_code == status and "internal detail" not in response.text
    if status == 429:
        assert response.headers["Retry-After"] == "3"


async def test_brief_save_database_failure_is_explicit(client, pool):
    pool.execute.side_effect = OSError("private connection detail")
    response = await client.post(
        "/api/v1/market-brief/saved",
        json={
            "id": str(uuid4()),
            "question": "Rates?",
            "summary": "Definition",
            "sources": [],
        },
    )
    assert response.status_code == 503 and "private connection" not in response.text


async def test_manual_forecast_respects_worker_lock_and_releases_on_failure(
    client, application, pool
):
    connection = pool.acquire.return_value.__aenter__.return_value
    connection.fetchval.return_value = False
    calculate = AsyncMock(side_effect=daily_forecasts.ForecastUnavailableError("No model"))
    application.state.daily_forecast_engine.calculate = calculate
    response = await client.post("/api/v1/forecasts/EUR")
    assert response.status_code == 429
    calculate.assert_not_awaited()
    connection.fetchval.return_value = True
    response = await client.post("/api/v1/forecasts/JPY")
    assert response.status_code == 503
    connection.execute.assert_awaited_with("SELECT pg_advisory_unlock(41027, 1)")
    calculate.side_effect = OSError("database password")
    response = await client.post("/api/v1/forecasts/GBP")
    assert response.status_code == 503 and "password" not in response.text
    assert (await client.post("/api/v1/forecasts/RUB")).status_code == 422


async def test_forecast_get_and_chart_errors_are_explicit(client, pool, monkeypatch):
    monkeypatch.setattr(daily_forecasts, "table", AsyncMock(side_effect=OSError))
    assert (await client.get("/api/v1/forecasts")).status_code == 503
    pool.fetch.side_effect = OSError
    assert (await client.get("/api/v1/rates/EUR/history")).status_code == 503
