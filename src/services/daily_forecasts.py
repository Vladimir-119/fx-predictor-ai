"""Общий расчёт, неизменяемые прогнозы и публикация активной версии в PostgreSQL."""

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, time
from threading import RLock
from time import monotonic
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import asyncpg
import httpx
import mlflow.pyfunc
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from starlette.concurrency import run_in_threadpool

from src.config import Settings
from src.forecast_schemas import DailyForecast, ForecastEntry, ForecastModel, ForecastTable, Quote
from src.ml.direction_features import FEATURE_SET, FEATURES, MIN_HISTORY, QUOTES, latest
from src.services import rates

log = logging.getLogger(__name__)
HEAD_SQL = """INSERT INTO forecast_heads (pair, forecast_id) VALUES ($1, $2)
ON CONFLICT (pair) DO UPDATE SET forecast_id=EXCLUDED.forecast_id, updated_at=now()
WHERE forecast_heads.forecast_id IS DISTINCT FROM EXCLUDED.forecast_id"""
FIND_SQL = """SELECT id, result FROM daily_forecasts
WHERE pair=$1 AND as_of=$2 AND model_name=$3 AND model_version=$4 AND input_hash=$5"""
HISTORY_SQL = """SELECT dollar.rate_date AS date,
CASE WHEN $1='EUR' THEN 1.0/dollar.value ELSE other.value/dollar.value END AS rate
FROM exchange_rates dollar LEFT JOIN exchange_rates other
ON other.source='ecb' AND other.base='EUR' AND other.rate_type='reference'
AND other.rate_date=dollar.rate_date AND other.quote=$1
WHERE dollar.source='ecb' AND dollar.base='EUR' AND dollar.rate_type='reference'
AND dollar.quote='USD' AND dollar.rate_date <= $2 AND ($1='EUR' OR other.value IS NOT NULL)
ORDER BY dollar.rate_date DESC LIMIT $3"""


class ForecastUnavailableError(RuntimeError):
    pass


@dataclass
class LoadedDirection:
    predictor: mlflow.pyfunc.PyFuncModel
    model: ForecastModel
    metadata: dict


class ModelStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        self.models: dict[str, LoadedDirection] = {}
        self.lock = RLock()

    def get(self, quote: Quote) -> LoadedDirection:
        with self.lock:
            settings = self.settings
            name = f"{settings.direction_model_prefix}-{quote.lower()}-direction"
            client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
            selected = client.get_model_version_by_alias(name, settings.direction_model_alias)
            if quote in self.models and self.models[quote].model.version == str(selected.version):
                return self.models[quote]
            predictor = mlflow.pyfunc.load_model(f"models:/{name}/{selected.version}")
            metadata = predictor.metadata.metadata or {}
            if (
                metadata.get("pair") != f"USD/{quote}"
                or metadata.get("feature_set") != FEATURE_SET
                or metadata.get("features") != FEATURES
                or metadata.get("target") != "next_publication_return_distribution"
            ):
                raise ForecastUnavailableError("The registered model has an incompatible contract")
            loaded = LoadedDirection(
                predictor,
                ForecastModel(
                    name=name,
                    version=str(selected.version),
                    run_id=selected.run_id,
                    family=metadata["family"],
                    evaluation_run_id=metadata["evaluation_run_id"],
                ),
                metadata,
            )
            self.models[quote] = loaded
            return loaded


def build_forecast(
    history: pd.DataFrame, loaded: LoadedDirection, now: datetime, digest: str
) -> DailyForecast:
    output = loaded.predictor.predict(latest(history))
    if not isinstance(output, pd.DataFrame) or len(output) != 1:
        raise ForecastUnavailableError("The model returned an invalid distribution")
    row = output.iloc[0]
    values = row[["probability_up", "log_return", "lower_return", "upper_return"]].to_numpy(
        dtype=float
    )
    if not np.isfinite(values).all():
        raise ForecastUnavailableError("The model returned nonfinite values")
    p = float(row.probability_up)
    supported = bool(loaded.metadata["validated_signal"])
    threshold = float(loaded.metadata["signal_threshold"])
    direction = "uncertain"
    if supported and p >= threshold:
        direction = "up"
    elif supported and p <= 1 - threshold:
        direction = "down"
    last_rate = float(history.rate.iloc[-1])
    as_of = history.date.iloc[-1].date()
    return DailyForecast(
        pair=loaded.metadata["pair"],
        as_of=as_of,
        forecast_date=rates.next_publication_date(as_of),
        last_rate=last_rate,
        predicted_rate=last_rate * np.exp(float(row.log_return)),
        lower_rate=last_rate * np.exp(float(row.lower_return)),
        upper_rate=last_rate * np.exp(float(row.upper_return)),
        probability_up=p,
        direction=direction,
        quality="cv_supported" if supported else "baseline",
        model=loaded.model,
        input_hash=digest,
        created_at=now,
    )


def parse_result(value: str | dict) -> DailyForecast:
    return (
        DailyForecast.model_validate_json(value)
        if isinstance(value, str)
        else DailyForecast.model_validate(value)
    )


class ForecastEngine:
    def __init__(self, settings: Settings) -> None:
        self.models = ModelStore(settings)
        self.slots = asyncio.Semaphore(2)

    async def calculate(
        self, quote: Quote, connection: asyncpg.Connection, now: datetime, *, force: bool = False
    ) -> DailyForecast:
        async with self.slots:
            rows = await connection.fetch(HISTORY_SQL, quote, now.date(), MIN_HISTORY)
            history = pd.DataFrame([dict(row) for row in reversed(rows)])
            if len(history) < MIN_HISTORY:
                raise ForecastUnavailableError("Not enough ECB observations")
            history["date"] = pd.to_datetime(history.date)
            if history.date.iloc[-1].date() < rates.expected_latest_date(now):
                raise ForecastUnavailableError("ECB observations are stale")
            try:
                loaded = await run_in_threadpool(self.models.get, quote)
            except MlflowException as exc:
                raise ForecastUnavailableError(
                    "The pair's registered model is unavailable"
                ) from exc
            content = history.to_csv(
                index=False, date_format="%Y-%m-%d", float_format="%.17g", lineterminator="\n"
            )
            digest = hashlib.sha256(content.encode()).hexdigest()
            key = (
                f"USD/{quote}",
                history.date.iloc[-1].date(),
                loaded.model.name,
                loaded.model.version,
                digest,
            )
            cached = await connection.fetchrow(FIND_SQL, *key)
            if cached is not None and not force:
                await connection.execute(HEAD_SQL, key[0], cached["id"])
                return parse_result(cached["result"])
            result = await run_in_threadpool(build_forecast, history, loaded, now, digest)
            async with connection.transaction():
                await connection.execute(
                    """INSERT INTO daily_forecasts
                    (pair, as_of, forecast_date, model_name, model_version, input_hash, result)
                    VALUES ($1,$2,$3,$4,$5,$6,$7::jsonb) ON CONFLICT DO NOTHING""",
                    result.pair,
                    result.as_of,
                    result.forecast_date,
                    result.model.name,
                    result.model.version,
                    digest,
                    result.model_dump_json(),
                )
                saved = await connection.fetchrow(FIND_SQL, *key)
                await connection.execute(HEAD_SQL, result.pair, saved["id"])
            return parse_result(saved["result"])


async def table(pool: asyncpg.Pool, now: datetime) -> ForecastTable:
    published = await rates.latest_rates(pool, now)
    records = await pool.fetch(
        """SELECT f.pair, f.result FROM forecast_heads h
        JOIN daily_forecasts f ON f.id=h.forecast_id ORDER BY f.pair"""
    )
    by_pair = {row["pair"]: parse_result(row["result"]) for row in records}
    entries = []
    for quote in QUOTES:
        result = by_pair.get(f"USD/{quote}")
        stale = result is not None and (result.as_of != published.rate_date or published.stale)
        entries.append(
            ForecastEntry(
                quote=quote,
                forecast=result,
                status="pending" if result is None else "stale" if stale else "ready",
            )
        )
    return ForecastTable(rate_date=published.rate_date, forecasts=entries)


def publication_window(now: datetime) -> bool:
    local = now.astimezone(ZoneInfo("Europe/Berlin"))
    return rates.is_publication_day(local.date()) and time(15, 55) <= local.time() <= time(17, 30)


async def run_worker(pool: asyncpg.Pool, settings: Settings) -> None:
    engine = ForecastEngine(settings)
    next_update = 0.0
    while True:
        now = datetime.now(UTC)
        if monotonic() >= next_update:
            try:
                count = await rates.update_rates(pool, settings)
                log.info("rates_updated", extra={"observations": count})
            except (
                httpx.HTTPError,
                ElementTree.ParseError,
                KeyError,
                asyncpg.PostgresError,
                OSError,
                ValueError,
                TimeoutError,
            ) as exc:
                log.warning("rate_update_failed", extra={"error_type": type(exc).__name__})
            interval = (
                settings.forecast_poll_seconds
                if publication_window(now)
                else settings.update_interval_seconds
            )
            next_update = monotonic() + interval
        try:
            async with pool.acquire() as connection:
                locked = await connection.fetchval("SELECT pg_try_advisory_lock(41027, 1)")
                if locked:
                    try:
                        for quote in QUOTES:
                            try:
                                result = await engine.calculate(quote, connection, now)
                                log.info(
                                    "forecast_ready",
                                    extra={
                                        "pair": result.pair,
                                        "as_of": str(result.as_of),
                                        "version": result.model.version,
                                    },
                                )
                            except (
                                ForecastUnavailableError,
                                ValueError,
                                OSError,
                                TimeoutError,
                            ) as exc:
                                log.warning(
                                    "forecast_unavailable",
                                    extra={
                                        "pair": f"USD/{quote}",
                                        "error_type": type(exc).__name__,
                                    },
                                )
                    finally:
                        await connection.execute("SELECT pg_advisory_unlock(41027, 1)")
        except (asyncpg.PostgresError, OSError, TimeoutError) as exc:
            log.warning("forecast_database_unavailable", extra={"error_type": type(exc).__name__})
        # Entering the publication window shortens the next fetch, even after an hourly cycle.
        if publication_window(datetime.now(UTC)):
            next_update = min(next_update, monotonic() + settings.forecast_poll_seconds)
        await asyncio.sleep(settings.forecast_poll_seconds)
