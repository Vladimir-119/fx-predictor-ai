"""Сохранённые прогнозы четырёх пар; старый API rates-v1 остаётся совместимым."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

Quote = Literal["EUR", "JPY", "GBP", "CNY"]
Pair = Literal["USD/EUR", "USD/JPY", "USD/GBP", "USD/CNY"]


class ForecastModel(BaseModel):
    name: str
    version: str
    run_id: str
    family: str
    evaluation_run_id: str


class DailyForecast(BaseModel):
    pair: Pair
    source: Literal["ecb"] = "ecb"
    as_of: date
    forecast_date: date
    last_rate: float = Field(gt=0, allow_inf_nan=False)
    predicted_rate: float = Field(gt=0, allow_inf_nan=False)
    lower_rate: float = Field(gt=0, allow_inf_nan=False)
    upper_rate: float = Field(gt=0, allow_inf_nan=False)
    interval_level: float = 0.8
    probability_up: float = Field(ge=0, le=1, allow_inf_nan=False)
    direction: Literal["up", "down", "uncertain"]
    quality: Literal["cv_supported", "baseline"]
    model: ForecastModel
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    created_at: datetime

    @model_validator(mode="after")
    def valid_interval(self) -> "DailyForecast":
        if (
            self.forecast_date <= self.as_of
            or not self.lower_rate <= self.predicted_rate <= self.upper_rate
        ):
            raise ValueError("Invalid forecast horizon or interval")
        return self


class ForecastEntry(BaseModel):
    quote: Quote
    status: Literal["ready", "stale", "pending"]
    forecast: DailyForecast | None = None


class ForecastTable(BaseModel):
    rate_date: date
    forecasts: list[ForecastEntry]
