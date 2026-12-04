"""Масштабно-инвариантные признаки; строка t использует только курсы до t."""

import numpy as np
import pandas as pd

FEATURE_SET = "returns-v2"
FEATURES = [
    "return_1",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_5",
    "return_5",
    "return_20",
    "volatility_5",
    "volatility_20",
    "volatility_60",
    "momentum_5",
    "momentum_20",
    "day_sin",
    "day_cos",
]
MIN_HISTORY = 66
QUOTES = ("EUR", "JPY", "GBP", "CNY")


def features(history: pd.DataFrame) -> pd.DataFrame:
    if (
        history.date.duplicated().any()
        or not history.date.is_monotonic_increasing
        or history.date.isna().any()
        or not np.isfinite(history.rate).all()
        or (history.rate <= 0).any()
    ):
        raise ValueError("History needs unique ordered dates and positive finite rates")
    frame = history.copy()
    logs = np.log(frame.rate)
    returns = logs.diff()
    frame["return_1"] = returns
    for lag in range(1, 6):
        frame[f"lag_{lag}"] = returns.shift(lag)
    for window in (5, 20):
        frame[f"return_{window}"] = logs.diff(window)
    for window in (5, 20, 60):
        frame[f"volatility_{window}"] = returns.rolling(window).std()
    for window in (5, 20):
        scale = frame.volatility_20.clip(lower=1e-8) * np.sqrt(window)
        frame[f"momentum_{window}"] = frame[f"return_{window}"] / scale
    weekday = pd.to_datetime(frame.date).dt.dayofweek
    frame["day_sin"] = np.sin(2 * np.pi * weekday / 5)
    frame["day_cos"] = np.cos(2 * np.pi * weekday / 5)
    return frame


def training_frame(history: pd.DataFrame) -> pd.DataFrame:
    frame = features(history)
    frame["target_date"] = frame.date.shift(-1)
    frame["target_rate"] = frame.rate.shift(-1)
    frame["target_return"] = np.log(frame.target_rate / frame.rate)
    return frame.dropna(subset=[*FEATURES, "target_return", "target_date"]).reset_index(drop=True)


def latest(history: pd.DataFrame) -> pd.DataFrame:
    if len(history) < MIN_HISTORY:
        raise ValueError(f"At least {MIN_HISTORY} published rates are required")
    inputs = features(history).iloc[[-1]][FEATURES]
    if not np.isfinite(inputs.to_numpy()).all():
        raise ValueError("The latest feature vector is incomplete")
    return inputs
