"""Неизменяемый снимок четырёх USD-кроссов из официальных курсов в PostgreSQL."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import asyncpg
import numpy as np
import pandas as pd

from src.config import Settings
from src.ml.direction_features import QUOTES
from src.services import rates


async def collect(settings: Settings, root: Path) -> Path:
    pool = await asyncpg.create_pool(
        settings.database_url.get_secret_value(),
        min_size=1,
        max_size=2,
        timeout=10,
        command_timeout=180,
    )
    try:
        await rates.update_rates(
            pool,
            settings.model_copy(
                update={
                    "ecb_history_url": settings.ecb_full_history_url,
                }
            ),
        )
        rows = await pool.fetch(
            """SELECT rate_date, quote, value FROM exchange_rates
            WHERE source='ecb' AND base='EUR' AND rate_type='reference'
              AND quote IN ('USD','JPY','GBP','CNY') ORDER BY rate_date"""
        )
    finally:
        await pool.close()
    raw = pd.DataFrame([dict(row) for row in rows])
    if raw.empty:
        raise ValueError("No ECB history is available")
    pivot = raw.pivot(index="rate_date", columns="quote", values="value").sort_index()
    pivot = pivot.loc[pivot.index <= datetime.now(UTC).date()]
    if "USD" not in pivot.columns or pivot.USD.isna().any():
        raise ValueError("USD observations are missing")
    cross = pd.DataFrame({"EUR": 1 / pivot.USD})
    for quote in QUOTES[1:]:
        cross[quote] = pivot[quote] / pivot.USD
    cross.index.name = "date"
    content = cross.to_csv(lineterminator="\n").encode()
    digest = hashlib.sha256(content).hexdigest()
    directory = root / digest
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "rates.csv"
    manifest = {
        "sha256": digest,
        "source": "ECB PostgreSQL exchange_rates",
        "url": settings.ecb_full_history_url,
        "base": "USD",
        "quotes": list(QUOTES),
        "transformation": "EUR=1/EURUSD; other USD crosses=EURXXX/EURUSD, same date",
        "first_date": str(cross.index.min()),
        "last_date": str(cross.index.max()),
        "observations": {quote: int(cross[quote].notna().sum()) for quote in QUOTES},
    }
    if path.exists() and path.read_bytes() != content:
        raise ValueError("An immutable snapshot was modified")
    if not path.exists():
        path.write_bytes(content)
        path.with_name("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def load(path: Path) -> tuple[pd.DataFrame, dict]:
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Direction snapshot checksum differs")
    frame = pd.read_csv(path, parse_dates=["date"])
    if (
        frame.date.duplicated().any()
        or not frame.date.is_monotonic_increasing
        or frame.date.isna().any()
        or set(frame.columns) != {"date", *QUOTES}
    ):
        raise ValueError("Direction snapshot has an invalid schema")
    values = frame[list(QUOTES)].to_numpy()
    present = values[~np.isnan(values)]
    if not np.isfinite(present).all() or (present <= 0).any():
        raise ValueError("Direction snapshot has invalid rates")
    return frame, manifest
