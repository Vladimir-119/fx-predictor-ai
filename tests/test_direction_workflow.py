"""Полный маленький MLflow workflow и неизменяемые снимки без внешней сети."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.ml import direction_data, direction_report, direction_train
from src.ml.direction_features import FEATURES, training_frame


async def test_official_snapshot_crosses_repeatability_and_integrity(
    settings, tmp_path, monkeypatch
):
    pool = MagicMock()
    pool.close = AsyncMock()
    rows = [
        {"rate_date": day, "quote": quote, "value": value}
        for day in pd.date_range("2025-01-02", periods=3).date
        for quote, value in (("USD", 1.25), ("JPY", 200), ("GBP", 0.9), ("CNY", 8))
    ]
    pool.fetch = AsyncMock(return_value=rows)
    monkeypatch.setattr(direction_data.asyncpg, "create_pool", AsyncMock(return_value=pool))
    update = AsyncMock()
    monkeypatch.setattr(direction_data.rates, "update_rates", update)
    snapshot = await direction_data.collect(settings, tmp_path)
    frame, manifest = direction_data.load(snapshot)
    assert frame.EUR.iloc[0] == 0.8 and frame.JPY.iloc[0] == 160
    assert frame.GBP.iloc[0] == 0.72 and frame.CNY.iloc[0] == 6.4
    assert await direction_data.collect(settings, tmp_path) == snapshot
    assert manifest["sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert settings.database_url.get_secret_value() not in json.dumps(manifest)
    snapshot.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        direction_data.load(snapshot)
    with pytest.raises(ValueError, match="modified"):
        await direction_data.collect(settings, tmp_path)
    pool.fetch.return_value = []
    with pytest.raises(ValueError, match="No ECB"):
        await direction_data.collect(settings, tmp_path)
    pool.fetch.return_value = [row for row in rows if row["quote"] != "USD"]
    with pytest.raises((ValueError, AttributeError)):
        await direction_data.collect(settings, tmp_path)


def test_snapshot_rejects_bad_schema_and_invalid_values(tmp_path):
    path = tmp_path / "rates.csv"
    for data in (
        "date,EUR,JPY,GBP,CNY\n2025-01-02,0,1,1,1\n",
        "date,EUR,JPY,GBP,CNY\n2025-01-02,1,1,1,1\n2025-01-02,1,1,1,1\n",
    ):
        path.write_text(data)
        path.with_name("manifest.json").write_text(
            json.dumps(
                {
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
        )
        with pytest.raises(ValueError):
            direction_data.load(path)


def test_full_four_pair_experiment_models_provenance_registry_and_report(
    settings, tmp_path, monkeypatch
):
    before = mlflow.get_tracking_uri()
    settings = settings.model_copy(
        update={
            "mlflow_tracking_uri": f"sqlite:///{tmp_path / 'tracking.db'}",
            "direction_model_prefix": "test-direction-usd",
        }
    )
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    experiment = client.create_experiment(
        "fx-predictor-ai-direction", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    # A deliberately learnable fixture: next direction depends on the return two steps earlier.
    returns = np.tile([0.004, 0.004, -0.004, -0.004], 188)[:750]
    frame = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=750)})
    for index, quote in enumerate(("EUR", "JPY", "GBP", "CNY"), start=1):
        frame[quote] = index * np.exp(np.cumsum(returns))
    snapshot = tmp_path / "rates.csv"
    frame.to_csv(snapshot, index=False)
    manifest = {
        "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "source": "synthetic-test",
    }
    snapshot.with_name("manifest.json").write_text(json.dumps(manifest))
    config = tmp_path / "direction.toml"
    config.write_text("""development_end=2021-12-31
diagnostic_end=2022-03-31
evaluation_size=63
refit_every=21
training_size=300
calibration_size=40
signal_threshold=0.6
bootstrap_samples=100
bootstrap_block=10
candidates=["prior","recent_prior","momentum","logistic","ridge_ar","catboost"]
""")
    repository = Path.cwd()
    for filename in ("uv.lock", "pyproject.toml"):
        shutil.copyfile(repository / filename, tmp_path / filename)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(direction_train, "Settings", lambda: settings)
    monkeypatch.setattr(
        sys,
        "argv",
        ["direction_train", "--config", str(config), "--snapshot", str(snapshot), "--promote"],
    )
    try:
        direction_train.main()
        report_path = next((tmp_path / "reports/direction").glob("*/result.json"))
        report = json.loads(report_path.read_text())
        assert len(report["results"]) == 4
        runs = client.search_runs([experiment], max_results=100)
        assert len(runs) == 33
        assert all(run.info.status == "FINISHED" for run in runs)
        assert sum("cv_brier" in run.data.metrics for run in runs) == 24
        for pair in report["results"]:
            assert pair["validated_signal"]
            assert len(pair["cv"]) == 6 and pair["audit"]["observations"] > 0
            selected = client.get_model_version_by_alias(pair["model_name"], "champion")
            assert str(selected.version) == pair["model_version"]
        eur = next(pair for pair in report["results"] if pair["pair"] == "USD/EUR")
        loaded = mlflow.pyfunc.load_model(f"models:/{eur['model_name']}/{eur['model_version']}")
        inputs = training_frame(frame[["date", "EUR"]].rename(columns={"EUR": "rate"}))[
            FEATURES
        ].tail(3)
        output = loaded.predict(inputs)
        assert output.probability_up.between(0, 1).all()
        monkeypatch.setattr(direction_report, "Settings", lambda: settings)
        png, csv, markdown = direction_report.create(report_path)
        assert png.stat().st_size > 10000 and len(pd.read_csv(csv)) == 24
        assert "USD/EUR" in markdown.read_text(encoding="utf-8")
        artifacts = client.list_artifacts(report["run_id"], "report")
        assert any(item.path.endswith("comparison.png") for item in artifacts)
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(before)
