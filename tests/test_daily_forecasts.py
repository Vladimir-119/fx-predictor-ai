"""Чтение без inference, кэш по версии/данным, восстановление и календарь публикаций."""

from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from xml.etree import ElementTree

import httpx
import numpy as np
import pandas as pd
import pytest

from src.forecast_schemas import ForecastModel
from src.ml.direction_features import FEATURE_SET, FEATURES
from src.services import daily_forecasts as daily


def history():
    return pd.DataFrame(
        {"date": pd.bdate_range(end="2026-10-07", periods=66), "rate": 1 + np.arange(66) / 1000}
    )


def model(quote="EUR", version="1", supported=False):
    predictor = MagicMock()
    predictor.predict.return_value = pd.DataFrame(
        {
            "probability_up": [0.7],
            "log_return": [0.001],
            "lower_return": [-0.01],
            "upper_return": [0.02],
        }
    )
    return daily.LoadedDirection(
        predictor,
        ForecastModel(
            name=f"test-{quote}",
            version=version,
            run_id="run",
            family="prior",
            evaluation_run_id="evaluation",
        ),
        {"pair": f"USD/{quote}", "validated_signal": supported, "signal_threshold": 0.6},
    )


class Connection:
    def __init__(self):
        self.data = history()
        self.saved = {}
        self.head = None

    async def fetch(self, query, *args):
        return self.data.iloc[::-1].to_dict("records")

    async def fetchrow(self, query, *args):
        return self.saved.get(args)

    async def execute(self, query, *args):
        if "INSERT INTO daily_forecasts" in query:
            pair, as_of, _, name, version, digest, payload = args
            key = pair, as_of, name, version, digest
            self.saved.setdefault(key, {"id": len(self.saved) + 1, "result": payload})
        elif query == daily.HEAD_SQL:
            self.head = args[1]

    @asynccontextmanager
    async def transaction(self):
        yield self


async def test_cache_survives_repeat_revisions_model_change_and_rollback(settings, monkeypatch):
    engine = daily.ForecastEngine(settings)
    loaded = model()
    monkeypatch.setattr(engine.models, "get", lambda quote: loaded)
    connection = Connection()
    now = datetime(2026, 10, 7, 18, tzinfo=UTC)
    first = await engine.calculate("EUR", connection, now)
    again = await engine.calculate("EUR", connection, now)
    assert first == again and len(connection.saved) == 1
    loaded.predictor.predict.assert_called_once()
    assert first.direction == "uncertain" and first.quality == "baseline"
    loaded.model = loaded.model.model_copy(update={"version": "2"})
    second = await engine.calculate("EUR", connection, now)
    assert second.model.version == "2" and len(connection.saved) == 2
    loaded.model = loaded.model.model_copy(update={"version": "1"})
    await engine.calculate("EUR", connection, now)
    assert connection.head == 1
    connection.data.loc[65, "rate"] += 0.001
    revised = await engine.calculate("EUR", connection, now)
    assert revised.input_hash != first.input_hash and len(connection.saved) == 3
    assert connection.head == 3


async def test_on_demand_recomputes_but_does_not_duplicate(settings, monkeypatch):
    engine = daily.ForecastEngine(settings)
    loaded = model()
    monkeypatch.setattr(engine.models, "get", lambda quote: loaded)
    connection = Connection()
    now = datetime(2026, 10, 7, 18, tzinfo=UTC)
    await engine.calculate("EUR", connection, now)
    await engine.calculate("EUR", connection, now, force=True)
    assert loaded.predictor.predict.call_count == 2 and len(connection.saved) == 1
    connection.data = connection.data.iloc[:10]
    with pytest.raises(daily.ForecastUnavailableError, match="Not enough"):
        await engine.calculate("EUR", connection, now)
    connection.data = history()
    with pytest.raises(daily.ForecastUnavailableError, match="stale"):
        await engine.calculate("EUR", connection, datetime(2026, 10, 9, 18, tzinfo=UTC))


@pytest.mark.parametrize("probability,direction", [(0.8, "up"), (0.2, "down"), (0.52, "uncertain")])
def test_direction_requires_both_research_support_and_confidence(probability, direction):
    loaded = model(supported=True)
    loaded.predictor.predict.return_value["probability_up"] = probability
    result = daily.build_forecast(history(), loaded, datetime.now(UTC), "a" * 64)
    assert result.direction == direction
    assert result.lower_rate < result.predicted_rate < result.upper_rate
    loaded.predictor.predict.return_value["log_return"] = np.nan
    with pytest.raises(daily.ForecastUnavailableError):
        daily.build_forecast(history(), loaded, datetime.now(UTC), "a" * 64)


@pytest.mark.parametrize(
    "value,expected",
    [
        (datetime(2026, 7, 1, 14, tzinfo=UTC), True),
        (datetime(2026, 12, 4, 15, tzinfo=UTC), True),
        (datetime(2026, 12, 4, 13, tzinfo=UTC), False),
        (datetime(2026, 12, 5, 15, tzinfo=UTC), False),
    ],
)
def test_publication_window_tracks_european_dst_and_business_days(value, expected):
    assert daily.publication_window(value) is expected


async def test_get_forecasts_only_reads_database_and_marks_old_rows(client, pool, monkeypatch):
    result = daily.build_forecast(history(), model(), datetime.now(UTC), "a" * 64)
    monkeypatch.setattr(
        daily.rates,
        "latest_rates",
        AsyncMock(
            return_value=SimpleNamespace(
                rate_date=result.as_of,
                stale=False,
            )
        ),
    )
    pool.fetch.return_value = [{"pair": "USD/EUR", "result": result.model_dump_json()}]
    inference = MagicMock(side_effect=AssertionError("GET must not load a model"))
    monkeypatch.setattr(daily.ModelStore, "get", inference)
    response = await client.get("/api/v1/forecasts")
    assert response.status_code == 200
    entries = {item["quote"]: item for item in response.json()["forecasts"]}
    assert entries["EUR"]["status"] == "ready"
    assert entries["JPY"]["status"] == "pending"
    monkeypatch.setattr(
        daily.rates,
        "latest_rates",
        AsyncMock(
            return_value=SimpleNamespace(
                rate_date=result.forecast_date,
                stale=False,
            )
        ),
    )
    response = await client.get("/api/v1/forecasts")
    assert response.json()["forecasts"][0]["status"] == "stale"
    inference.assert_not_called()
    pool.execute.assert_not_awaited()


def test_model_store_checks_alias_without_reloading_same_version(settings, monkeypatch):
    client = MagicMock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(version="1", run_id="run")
    monkeypatch.setattr(daily, "MlflowClient", lambda **kwargs: client)
    predictor = MagicMock()
    predictor.metadata.metadata = {
        "pair": "USD/EUR",
        "feature_set": FEATURE_SET,
        "features": FEATURES,
        "target": "next_publication_return_distribution",
        "family": "logistic",
        "evaluation_run_id": "evaluation",
    }
    download = MagicMock(return_value=predictor)
    monkeypatch.setattr(daily.mlflow.pyfunc, "load_model", download)
    store = daily.ModelStore(settings)
    assert store.get("EUR") is store.get("EUR")
    assert client.get_model_version_by_alias.call_count == 2
    download.assert_called_once()
    with pytest.raises(daily.ForecastUnavailableError, match="incompatible"):
        store.get("JPY")


@pytest.mark.parametrize(
    "source_error",
    [httpx.ConnectError("offline"), ElementTree.ParseError("bad XML"), KeyError("currency")],
)
async def test_source_failure_does_not_stop_recovery_checks(settings, monkeypatch, source_error):
    settings = settings.model_copy(update={"forecast_poll_seconds": 30})
    pool, connection = MagicMock(), AsyncMock()
    connection.fetchval.return_value = True
    pool.acquire.return_value.__aenter__.return_value = connection
    monkeypatch.setattr(daily.rates, "update_rates", AsyncMock(side_effect=source_error))
    calculate = AsyncMock(side_effect=daily.ForecastUnavailableError("No model"))
    monkeypatch.setattr(daily.ForecastEngine, "calculate", calculate)
    monkeypatch.setattr(daily.asyncio, "sleep", AsyncMock(side_effect=StopAsyncIteration))
    with pytest.raises(StopAsyncIteration):
        await daily.run_worker(pool, settings)
    assert calculate.await_count == 4
    connection.execute.assert_awaited_once_with("SELECT pg_advisory_unlock(41027, 1)")
