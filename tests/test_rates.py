"""Календарь публикаций, парсинг источника и повторное обновление."""

import asyncio
from datetime import UTC, date, datetime, time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pandas as pd
import pytest

from src.services import rates

XML = b"""<Envelope><Cube><Cube time="2026-10-07">
<Cube currency="USD" rate="1.2"/><Cube currency="JPY" rate="180"/>
</Cube></Cube></Envelope>"""


def test_calendar_handles_weekends_target_holidays_and_publication_cutoff():
    assert rates.next_publication_date(date(2026, 10, 9)) == date(2026, 10, 12)
    assert rates.next_publication_date(date(2026, 4, 2)) == date(2026, 4, 7)
    assert rates.next_publication_date(date(2026, 12, 24)) == date(2026, 12, 28)
    assert rates.expected_latest_date(datetime(2026, 10, 8, 12, tzinfo=UTC)) == date(2026, 10, 7)
    assert rates.expected_latest_date(datetime(2026, 10, 8, 15, tzinfo=UTC)) == date(2026, 10, 8)
    assert rates.expected_latest_date(datetime(2026, 10, 11, 15, tzinfo=UTC)) == date(2026, 10, 9)


async def test_source_is_validated_and_imports_are_atomic(settings, monkeypatch, tmp_path):
    rows = rates.parse_ecb_xml(XML)
    assert len(rows) == 2
    assert rows[0].rate_date == date(2026, 10, 7)
    assert rows[0].base == "EUR" and rows[0].quote == "USD"
    for invalid in (
        b"not XML",
        b"<Envelope/>",
        XML.replace(b"1.2", b"0"),
        XML.replace(b"JPY", b"USD"),
        b'<!DOCTYPE Envelope [<!ENTITY rate "1.2">]><Envelope/>',
        '<!DOCTYPE Envelope [<!ENTITY rate "1.2">]><Envelope/>'.encode("utf-16"),
    ):
        with pytest.raises(ValueError):
            rates.parse_ecb_xml(invalid)

    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=XML))
    original = httpx.AsyncClient
    monkeypatch.setattr(rates.httpx, "AsyncClient", lambda **kwargs: original(transport=transport))
    connection = AsyncMock()
    connection.transaction = MagicMock()
    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    assert await rates.update_rates(pool, settings) == 2
    connection.executemany.assert_awaited_once()
    sql, values = connection.executemany.call_args.args
    assert "ON CONFLICT" in sql
    assert values[0] == ("ecb", "EUR", "USD", "reference", date(2026, 10, 7), 1.2)
    snapshot = tmp_path / "ecb.csv"
    pd.DataFrame(
        [
            {
                "date": "2020-01-01",
                "base": "EUR",
                "quote": "USD",
                "type": "reference",
                "value": 1.1,
            },
            {
                "date": "2026-10-07",
                "base": "EUR",
                "quote": "USD",
                "type": "reference",
                "value": 1.2,
            },
        ]
    ).to_csv(snapshot, index=False)
    monkeypatch.setattr(rates, "RAW_PATH", snapshot)
    monkeypatch.setattr(rates, "verify_snapshot", MagicMock())
    assert await rates.import_snapshot(pool) == 1
    assert connection.executemany.call_args.args[1][0][-1] == 1.2


async def test_oversized_ecb_response_is_rejected_before_database_write(settings, monkeypatch):
    monkeypatch.setattr(rates, "MAX_ECB_XML_BYTES", 16)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=XML))
    original = httpx.AsyncClient
    monkeypatch.setattr(rates.httpx, "AsyncClient", lambda **kwargs: original(transport=transport))
    pool = AsyncMock()
    with pytest.raises(ValueError, match="size limit"):
        await rates.update_rates(pool, settings)
    pool.acquire.assert_not_called()


async def test_rates_are_normalized_and_history_is_sorted(pool):
    now = datetime(2026, 10, 8, 12, tzinfo=UTC)
    pool.fetch.return_value = [
        {"quote": "USD", "value": 1.2, "rate_date": date(2026, 10, 7)},
        {"quote": "JPY", "value": 180, "rate_date": date(2026, 10, 7)},
    ]
    result = await rates.latest_rates(pool, now)
    assert not result.stale
    assert {row.quote: row.value for row in result.rates} == pytest.approx(
        {"EUR": 1 / 1.2, "USD": 1, "JPY": 150}
    )
    pool.fetch.return_value = [
        {"rate_date": date(2026, 10, 7), "value": 1.2},
        {"rate_date": date(2026, 10, 6), "value": 1.25},
    ]
    history = await rates.load_history(pool, now.date())
    assert history.rate.tolist() == pytest.approx([0.8, 1 / 1.2])
    pool.fetch.return_value = []
    assert (await rates.load_history(pool, now.date())).empty
    with pytest.raises(ValueError, match="missing"):
        await rates.latest_rates(pool, now)
    pool.fetch.return_value = [{"quote": "JPY", "value": 180, "rate_date": now.date()}]
    with pytest.raises(ValueError, match="USD"):
        await rates.latest_rates(pool, now)


async def test_worker_retries_after_source_failure(settings, pool, monkeypatch):
    updater = AsyncMock(side_effect=[httpx.ConnectError("offline"), 2])
    sleeper = AsyncMock(side_effect=[None, asyncio.CancelledError()])
    monkeypatch.setattr(rates, "update_rates", updater)
    monkeypatch.setattr(rates.asyncio, "sleep", sleeper)
    with pytest.raises(asyncio.CancelledError):
        await rates.run_worker(pool, settings)
    assert updater.await_count == 2
    assert sleeper.await_count == 2


@pytest.mark.parametrize(
    "day,expected",
    [
        (date(2026, 7, 1), "2026-07-02T14:00:00+00:00"),
        (date(2026, 12, 4), "2026-12-07T15:00:00+00:00"),
    ],
)
async def test_next_publication_time_respects_dst_and_weekends(pool, day, expected):
    pool.fetch.return_value = [{"quote": "USD", "rate_date": day, "value": 1.25}]
    result = await rates.latest_rates(pool, datetime.combine(day, time(18), UTC))
    assert result.next_publication_at.isoformat() == expected


async def test_reference_rate_changes(client, pool):
    pool.fetch.return_value = [
        {"quote": "USD", "rate_date": date(2026, 10, 7), "value": 1.2},
        {"quote": "JPY", "rate_date": date(2026, 10, 7), "value": 180},
        {"quote": "CNY", "rate_date": date(2026, 10, 7), "value": 8},
        {"quote": "USD", "rate_date": date(2026, 10, 6), "value": 1.25},
        {"quote": "JPY", "rate_date": date(2026, 10, 6), "value": 200},
    ]
    data = (await client.get("/api/v1/rates")).json()
    assert data["previous_date"] == "2026-10-06"
    changes = {row["quote"]: row["change_pct"] for row in data["rates"]}
    assert changes["EUR"] == pytest.approx((1.25 / 1.2 - 1) * 100)
    assert changes["JPY"] == pytest.approx(-6.25)
    assert changes["CNY"] is None


async def test_chart_history_uses_ten_calendar_days_and_usd_cross_rates(client, pool):
    pool.fetch.return_value = [
        {"quote": "USD", "rate_date": date(2026, 12, 1), "value": 1.2},
        {"quote": "JPY", "rate_date": date(2026, 12, 1), "value": 180},
        {"quote": "USD", "rate_date": date(2026, 12, 2), "value": 1.25},
        {"quote": "JPY", "rate_date": date(2026, 12, 2), "value": 200},
    ]
    response = await client.get("/api/v1/rates/JPY/history")
    assert response.status_code == 200
    assert response.json()["points"] == [
        {"date": "2026-12-01", "value": 150.0},
        {"date": "2026-12-02", "value": 160.0},
    ]
    _, start, end, quote = pool.fetch.await_args.args
    assert (end - start).days == 9
    assert quote == "JPY"
