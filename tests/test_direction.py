"""Причинность признаков, временная калибровка и честная оценка направления."""

import numpy as np
import pandas as pd
import pytest

from src.ml.direction_features import FEATURES, features, latest, training_frame
from src.ml.direction_model import DirectionModel
from src.ml.direction_train import Protocol, metrics, paired_interval, walk_forward


def history(size=750):
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0001, 0.006, size)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2020-01-01", periods=size),
            "rate": 0.8 * np.exp(np.cumsum(returns)),
        }
    )


def protocol():
    return Protocol(
        development_end="2025-01-01",
        diagnostic_end="2025-07-01",
        evaluation_size=63,
        refit_every=21,
        training_size=300,
        calibration_size=40,
        bootstrap_samples=100,
        bootstrap_block=10,
        candidates=["prior", "recent_prior", "momentum", "logistic", "ridge_ar", "catboost"],
        signal_threshold=0.6,
    )


def test_future_rates_cannot_change_past_features_and_units_do_not_matter():
    data = history()
    original = features(data)[FEATURES]
    perturbed = data.copy()
    perturbed.loc[500:, "rate"] *= 10
    pd.testing.assert_frame_equal(original.iloc[:500], features(perturbed)[FEATURES].iloc[:500])
    scaled = features(data.assign(rate=data.rate * 100))[FEATURES]
    np.testing.assert_allclose(original.iloc[65:], scaled.iloc[65:], atol=1e-10)
    frame = training_frame(data)
    assert frame.target_date.iloc[-1] == data.date.iloc[-1]
    assert frame.date.iloc[-1] == data.date.iloc[-2]
    assert frame.target_return.iloc[-1] == pytest.approx(
        np.log(data.rate.iloc[-1] / data.rate.iloc[-2])
    )
    assert latest(data).shape == (1, len(FEATURES))


@pytest.mark.parametrize(
    "family", ["prior", "recent_prior", "momentum", "logistic", "ridge_ar", "catboost"]
)
def test_models_return_coherent_finite_distributions(family):
    frame = training_frame(history())
    model = DirectionModel(family, calibration_size=40).fit(
        frame[FEATURES], frame.target_return.to_numpy()
    )
    output = model.predict(frame[FEATURES].tail(10))
    assert output.probability_up.between(0, 1, inclusive="neither").all()
    assert np.isfinite(output.to_numpy()).all()
    assert (output.lower_return <= output.log_return).all()
    assert (output.log_return <= output.upper_return).all()
    assert ((output.log_return > 0) == (output.probability_up > 0.5)).all()


def test_walk_forward_never_uses_unavailable_labels():
    frame = training_frame(history())
    result, windows, _ = walk_forward(frame, np.arange(500, 563), "logistic", protocol())
    assert len(result) == 63 and len(windows) == 3
    assert (windows.train_target_end <= windows.forecast_origin_start).all()
    assert (windows.calibration_target_start <= windows.train_target_end).all()
    frame.loc[499, "target_date"] = frame.date.iloc[501]
    with pytest.raises(ValueError, match="unavailable"):
        walk_forward(frame, np.arange(500, 563), "logistic", protocol())


def test_direction_metrics_expose_class_imbalance_and_empty_signal_coverage():
    frame = pd.DataFrame(
        {
            "target_return": [0.01] * 8 + [-0.01] * 2 + [0],
            "probability_up": [0.55] * 11,
            "target_rate": [1.01] * 8 + [0.99] * 2 + [1],
            "predicted_rate": [1] * 11,
            "rate": [1] * 11,
            "lower_return": [-0.02] * 11,
            "upper_return": [0.02] * 11,
        }
    )
    result = metrics(frame, 0.6)
    assert result["direction_accuracy"] == 0.8
    assert result["balanced_accuracy"] == 0.5
    assert result["unchanged_observations"] == 1
    assert result["coverage"] == 0 and "confident_accuracy" not in result
    assert result["mae_skill"] == 0
    assert paired_interval(frame, frame, protocol()) == (0, 0)


def test_short_invalid_or_nonchronological_data_fails():
    with pytest.raises(ValueError):
        latest(history(20))
    with pytest.raises(ValueError):
        features(history().iloc[::-1])
    with pytest.raises(ValueError):
        features(history().assign(rate=0))


def test_calibration_report_uses_same_nonzero_population_as_direction_metrics(monkeypatch):
    from io import StringIO

    from src.ml import direction_train

    saved = {}
    monkeypatch.setattr(direction_train.mlflow, "log_metrics", lambda value: None)
    monkeypatch.setattr(
        direction_train.mlflow, "log_text", lambda text, path: saved.update({path: text})
    )
    frame = pd.DataFrame(
        {
            "target_return": [0.01, -0.01, 0],
            "probability_up": [0.8, 0.2, 0.9],
            "target_rate": [1.01, 0.99, 1],
            "predicted_rate": [1.005, 0.995, 1],
            "rate": [1, 1, 1],
            "lower_return": [-0.02] * 3,
            "upper_return": [0.02] * 3,
        }
    )
    result = direction_train.log_predictions(frame, "check", protocol())
    reliability = pd.read_csv(StringIO(saved["diagnostics/check_calibration.csv"]))
    assert reliability["count"].sum() == result["direction_observations"] == 2
