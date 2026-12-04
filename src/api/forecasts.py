"""Чтение сохранённых прогнозов для web и отдельный on-demand расчёт для API."""

from datetime import UTC, datetime

from asyncpg import PostgresError
from fastapi import APIRouter, HTTPException, Request

from src.forecast_schemas import DailyForecast, ForecastTable, Quote
from src.services import daily_forecasts

router = APIRouter(prefix="/api/v1/forecasts", tags=["Daily forecasts"])


@router.get("", response_model=ForecastTable)
async def current(request: Request) -> ForecastTable:
    try:
        return await daily_forecasts.table(request.app.state.db_pool, datetime.now(UTC))
    except (PostgresError, OSError, TimeoutError, ValueError) as exc:
        raise HTTPException(503, "Saved forecasts are temporarily unavailable.") from exc


@router.post("/{quote}", response_model=DailyForecast)
async def calculate(quote: Quote, request: Request) -> DailyForecast:
    try:
        async with request.app.state.db_pool.acquire() as connection:
            locked = await connection.fetchval("SELECT pg_try_advisory_lock(41027, 1)")
            if not locked:
                raise HTTPException(
                    429, "A forecast update is already running.", headers={"Retry-After": "2"}
                )
            try:
                return await request.app.state.daily_forecast_engine.calculate(
                    quote, connection, datetime.now(UTC), force=True
                )
            finally:
                await connection.execute("SELECT pg_advisory_unlock(41027, 1)")
    except daily_forecasts.ForecastUnavailableError as exc:
        raise HTTPException(503, str(exc)) from exc
    except (PostgresError, OSError, TimeoutError, ValueError) as exc:
        raise HTTPException(503, "Could not calculate the pair's forecast.") from exc
