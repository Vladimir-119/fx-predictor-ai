"""Загрузка ECB, публикационный календарь и история в PostgreSQL."""

import asyncio
import logging
from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import asyncpg
import httpx
import pandas as pd
from dateutil.easter import easter

from src import db, logging_config
from src.config import Settings, get_settings
from src.ml.data import RAW_PATH, verify_snapshot
from src.schemas import (
    ChartCurrency,
    DisplayRate,
    RateHistory,
    RateObservation,
    RatePoint,
    RatesResponse,
)

log = logging.getLogger(__name__)
MAX_ECB_XML_BYTES = 32 * 1024 * 1024
UPSERT_RATE = """
INSERT INTO exchange_rates (source, base, quote, rate_type, rate_date, value)
VALUES ($1, $2, $3, $4, $5, $6)
ON CONFLICT (source, base, quote, rate_type, rate_date)
DO UPDATE SET value = EXCLUDED.value, fetched_at = now()
"""


class EcbTreeBuilder(ElementTree.TreeBuilder):
    """Официальному XML не нужны DTD и подстановка пользовательских сущностей."""

    def doctype(self, name: str, public_id: str | None, system_id: str | None) -> None:
        raise ValueError("ECB XML must not contain a document type declaration")


def is_publication_day(day: date) -> bool:
    """Учесть выходные и TARGET-праздники современного календаря ECB."""
    holidays = {
        date(day.year, 1, 1),
        date(day.year, 5, 1),
        date(day.year, 12, 25),
        date(day.year, 12, 26),
        easter(day.year) - timedelta(days=2),
        easter(day.year) + timedelta(days=1),
    }
    return day.weekday() < 5 and day not in holidays


def next_publication_date(day: date) -> date:
    """Найти следующий день публикации вместо механического date + 1."""
    result = day + timedelta(days=1)
    while not is_publication_day(result):
        result += timedelta(days=1)
    return result


def expected_latest_date(now: datetime) -> date:
    """Дать ECB 30 минут после обычной публикации в 16:00 по Европе."""
    local = now.astimezone(ZoneInfo("Europe/Berlin"))
    result = local.date()
    if local.time() < time(16, 30):
        result -= timedelta(days=1)
    while not is_publication_day(result):
        result -= timedelta(days=1)
    return result


def parse_ecb_xml(content: bytes) -> list[RateObservation]:
    """Прочитать опубликованные даты и котировки из официального XML."""
    try:
        root = ElementTree.fromstring(
            content, parser=ElementTree.XMLParser(target=EcbTreeBuilder())
        )
    except ElementTree.ParseError as exc:
        raise ValueError("ECB returned invalid XML") from exc
    observations = []
    for daily in root.iter():
        if "time" not in daily.attrib:
            continue
        for currency in daily:
            observations.append(
                RateObservation(
                    base="EUR",
                    quote=currency.attrib["currency"],
                    rate_date=date.fromisoformat(daily.attrib["time"]),
                    value=float(currency.attrib["rate"]),
                )
            )
    if not observations:
        raise ValueError("ECB returned no exchange rates")
    keys = [(row.rate_date, row.quote) for row in observations]
    if len(keys) != len(set(keys)):
        raise ValueError("ECB returned duplicate rates")
    return observations


async def save_rates(pool: asyncpg.Pool, observations: list[RateObservation]) -> int:
    """Сохранить таблицу атомарно, повторная загрузка не создаёт дубликаты."""
    values = [
        (row.source, row.base, row.quote, row.rate_type, row.rate_date, row.value)
        for row in observations
    ]
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.executemany(UPSERT_RATE, values)
    return len(values)


async def update_rates(pool: asyncpg.Pool, settings: Settings) -> int:
    """Загрузить последние 90 дней и восполнить пропуски после остановки."""
    content = bytearray()
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        async with client.stream("GET", settings.ecb_history_url) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                if len(content) + len(chunk) > MAX_ECB_XML_BYTES:
                    raise ValueError("ECB response exceeds the size limit")
                content.extend(chunk)
    observations = parse_ecb_xml(bytes(content))
    return await save_rates(pool, observations)


async def import_snapshot(pool: asyncpg.Pool) -> int:
    """Загрузить последние 120 календарных дней снимка для запуска API."""
    verify_snapshot()
    raw = pd.read_csv(RAW_PATH)
    cutoff = pd.to_datetime(raw.date).max() - pd.Timedelta(days=120)
    recent = raw.loc[(pd.to_datetime(raw.date) >= cutoff) & (raw.type == "reference")]
    observations = [
        RateObservation(
            base=row.base, quote=row.quote, rate_date=date.fromisoformat(row.date), value=row.value
        )
        for row in recent.itertuples(index=False)
    ]
    return await save_rates(pool, observations)


async def load_history(pool: asyncpg.Pool | asyncpg.Connection, as_of: date) -> pd.DataFrame:
    """Получить только известные на указанную дату значения USD/EUR."""
    rows = await pool.fetch(
        """SELECT rate_date, value FROM exchange_rates
        WHERE source = 'ecb' AND base = 'EUR' AND quote = 'USD'
          AND rate_type = 'reference' AND rate_date <= $1
        ORDER BY rate_date DESC LIMIT 60""",
        as_of,
    )
    frame = pd.DataFrame(
        [{"date": row["rate_date"], "rate": 1.0 / row["value"]} for row in rows],
        columns=["date", "rate"],
    )
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


async def latest_rates(pool: asyncpg.Pool, now: datetime) -> RatesResponse:
    """Вернуть одну опубликованную таблицу, нормализованную через USD."""
    rows = await pool.fetch(
        """SELECT quote, value, rate_date FROM exchange_rates
        WHERE source = 'ecb' AND base = 'EUR' AND rate_type = 'reference'
          AND rate_date IN (SELECT DISTINCT rate_date FROM exchange_rates
              WHERE source = 'ecb' AND base = 'EUR' AND rate_type = 'reference'
                AND rate_date <= $1 ORDER BY rate_date DESC LIMIT 2)
        ORDER BY rate_date DESC, quote""",
        now.date(),
    )
    if not rows:
        raise ValueError("Rates are missing; run make update-rates")
    by_date: dict[date, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_date[row["rate_date"]][row["quote"]] = row["value"]
    dates = sorted(by_date, reverse=True)
    latest = dates[0]
    current = usd_quotes(by_date[latest])
    if not current:
        raise ValueError("ECB table has no USD quote")
    previous = dates[1] if len(dates) > 1 else None
    previous_quotes = usd_quotes(by_date[previous]) if previous else {}
    return RatesResponse(
        rate_date=latest,
        previous_date=previous,
        stale=latest < expected_latest_date(now),
        next_publication_at=datetime.combine(
            next_publication_date(latest), time(16), ZoneInfo("Europe/Berlin")
        ).astimezone(UTC),
        rates=[
            DisplayRate(
                quote=quote,
                value=value,
                change_pct=percentage_change(value, previous_quotes.get(quote)),
            )
            for quote, value in current.items()
        ],
    )


async def chart_history(pool: asyncpg.Pool, quote: ChartCurrency, now: datetime) -> RateHistory:
    """Справочные курсы ЕЦБ за десять календарных дней, без заполнения выходных."""
    end = now.astimezone(ZoneInfo("Europe/Berlin")).date()
    rows = await pool.fetch(
        """SELECT quote, value, rate_date FROM exchange_rates
        WHERE source = 'ecb' AND base = 'EUR' AND rate_type = 'reference'
          AND rate_date BETWEEN $1 AND $2 AND quote IN ('USD', $3)
        ORDER BY rate_date""",
        end - timedelta(days=9),
        end,
        quote,
    )
    by_date: dict[date, dict[str, float]] = defaultdict(dict)
    for row in rows:
        by_date[row["rate_date"]][row["quote"]] = row["value"]
    points = []
    for day, published in sorted(by_date.items()):
        value = usd_quotes(published).get(quote)
        if value is not None:
            points.append(RatePoint(date=day, value=value))
    return RateHistory(quote=quote, points=points)


def usd_quotes(published: dict[str, float]) -> dict[str, float]:
    dollar = published.get("USD")
    if dollar is None:
        return {}
    return {"EUR": 1.0 / dollar, **{quote: value / dollar for quote, value in published.items()}}


def percentage_change(current: float, previous: float | None) -> float | None:
    return (current - previous) / previous * 100 if previous is not None else None


async def run_worker(pool: asyncpg.Pool, settings: Settings) -> None:
    """Обновлять данные независимо от API и повторять после сбоя источника."""
    if settings.auto_forecasts_enabled:
        from src.services.daily_forecasts import run_worker as run_forecasts

        await run_forecasts(pool, settings)
        return
    while True:
        try:
            count = await update_rates(pool, settings)
        except (httpx.HTTPError, ValueError, KeyError, asyncpg.PostgresError, OSError) as exc:
            log.warning("rate_update_failed", extra={"error_type": type(exc).__name__})
        else:
            log.info("rates_updated", extra={"observations": count})
        await asyncio.sleep(settings.update_interval_seconds)


async def main() -> None:
    """Запустить выбранную команду данных: import, update или worker."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["import", "update", "backfill", "worker"])
    command = parser.parse_args().command
    settings = get_settings()
    if command == "backfill":
        settings = settings.model_copy(update={"ecb_history_url": settings.ecb_full_history_url})
    logging_config.setup_logging(settings.log_level)
    pool = await db.create_db_pool(settings)
    try:
        if command == "worker":
            await run_worker(pool, settings)
        elif command == "import":
            print(f"Imported {await import_snapshot(pool)} observations")
        else:
            print(f"Updated {await update_rates(pool, settings)} observations")
    finally:
        await db.close_db_pool(pool)


if __name__ == "__main__":
    asyncio.run(main())
