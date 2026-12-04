"""Временное сравнение направлений, артефакты и независимые модели в нашем MLflow."""

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
import tomllib
from datetime import date
from importlib.metadata import version
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss

from src.config import Settings
from src.ml import direction_data
from src.ml.direction_features import FEATURE_SET, FEATURES, QUOTES, training_frame
from src.ml.direction_model import DirectionModel

BASELINES = ("prior", "recent_prior", "momentum")


class Protocol(BaseModel):
    model_config = ConfigDict(extra="forbid")
    development_end: date
    diagnostic_end: date
    evaluation_size: int = Field(ge=63)
    refit_every: int = Field(ge=1)
    training_size: int = Field(ge=252)
    calibration_size: int = Field(ge=20)
    seed: int = 42
    signal_threshold: float = Field(ge=0.5, lt=1)
    bootstrap_samples: int = Field(ge=100)
    bootstrap_block: int = Field(ge=1)
    candidates: list[str]

    @model_validator(mode="after")
    def valid_protocol(self) -> "Protocol":
        if (
            self.development_end >= self.diagnostic_end
            or self.training_size <= self.calibration_size + 100
            or set(self.candidates) != {*BASELINES, "logistic", "ridge_ar", "catboost"}
            or len(self.candidates) != 6
        ):
            raise ValueError("Invalid chronological experiment protocol")
        return self


def fit(frame: pd.DataFrame, family: str, protocol: Protocol) -> DirectionModel:
    recent = frame.iloc[-protocol.training_size :]
    return DirectionModel(family, protocol.calibration_size, protocol.seed).fit(
        recent[FEATURES], recent.target_return.to_numpy()
    )


def walk_forward(
    frame: pd.DataFrame, indices: np.ndarray, family: str, protocol: Protocol
) -> tuple[pd.DataFrame, pd.DataFrame, DirectionModel]:
    records, windows = [], []
    model = None
    for offset in range(0, len(indices), protocol.refit_every):
        selected = indices[offset : offset + protocol.refit_every]
        start = int(selected[0])
        train = frame.iloc[max(0, start - protocol.training_size) : start]
        checking = frame.iloc[selected]
        if len(train) < 252 or train.target_date.max() > checking.date.min():
            raise ValueError("Training labels are unavailable at forecast origin")
        started = time.perf_counter()
        model = fit(train, family, protocol)
        outputs = model.predict(checking[FEATURES])
        result = checking[["date", "target_date", "rate", "target_rate", "target_return"]].copy()
        for column in outputs:
            result[column] = outputs[column].to_numpy()
        result["predicted_rate"] = result.rate * np.exp(result.log_return)
        records.append(result)
        windows.append(
            {
                "train_origin_start": str(train.date.min().date()),
                "train_target_end": str(train.target_date.max().date()),
                "calibration_target_start": str(
                    train.target_date.iloc[-protocol.calibration_size].date()
                ),
                "forecast_origin_start": str(checking.date.min().date()),
                "forecast_target_end": str(checking.target_date.max().date()),
                "seconds": time.perf_counter() - started,
            }
        )
    if model is None:
        raise ValueError("The evaluation period is empty")
    return pd.concat(records).reset_index(drop=True), pd.DataFrame(windows), model


def metrics(predictions: pd.DataFrame, threshold: float) -> dict[str, float]:
    nonzero = predictions.target_return != 0
    actual = (predictions.loc[nonzero, "target_return"] > 0).astype(int).to_numpy()
    probability = predictions.loc[nonzero, "probability_up"].to_numpy()
    predicted = probability >= 0.5
    confident = (probability >= threshold) | (probability <= 1 - threshold)
    error = np.abs(predictions.target_rate - predictions.predicted_rate)
    naive = np.abs(predictions.target_rate - predictions.rate).mean()
    result = {
        "observations": float(len(predictions)),
        "direction_observations": float(nonzero.sum()),
        "unchanged_observations": float((~nonzero).sum()),
        "direction_accuracy": float(np.mean(actual == predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "brier": float(brier_score_loss(actual, probability)),
        "log_loss": float(log_loss(actual, probability, labels=[0, 1])),
        "coverage": float(confident.mean()),
        "mae": float(error.mean()),
        "naive_mae": float(naive),
        "mae_skill": float(1 - error.mean() / naive) if naive else 0.0,
        "interval_80_coverage": float(
            (
                (predictions.target_return >= predictions.lower_return)
                & (predictions.target_return <= predictions.upper_return)
            ).mean()
        ),
    }
    if confident.any():
        result["confident_accuracy"] = float(np.mean(actual[confident] == predicted[confident]))
    for state, label in ((1, "up_recall"), (0, "down_recall")):
        if (actual == state).any():
            result[label] = float(
                predicted[actual == state].mean() if state else (~predicted[actual == state]).mean()
            )
    return result


def paired_interval(
    candidate: pd.DataFrame, baseline: pd.DataFrame, protocol: Protocol
) -> tuple[float, float]:
    actual = candidate.target_return.to_numpy()
    mask = actual != 0
    actual = actual[mask] > 0
    left = candidate.probability_up.to_numpy()[mask] >= 0.5
    right = baseline.probability_up.to_numpy()[mask] >= 0.5
    n = len(actual)
    block = min(protocol.bootstrap_block, n)
    rng = np.random.default_rng(protocol.seed)
    gains = []
    for _ in range(protocol.bootstrap_samples):
        starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
        ids = np.concatenate([np.arange(start, start + block) for start in starts])[:n]
        if actual[ids].all() or not actual[ids].any():
            continue
        gain = 0.0
        for state in (False, True):
            selected = ids[actual[ids] == state]
            gain += (np.mean(left[selected] == state) - np.mean(right[selected] == state)) / 2
        gains.append(gain)
    tail = 0.05 / (2 * 3)  # Three learned families, conservative simultaneous interval.
    return tuple(float(value) for value in np.quantile(gains, [tail, 1 - tail]))


def log_predictions(frame: pd.DataFrame, label: str, protocol: Protocol) -> dict[str, float]:
    result = metrics(frame, protocol.signal_threshold)
    mlflow.log_metrics({f"{label}_{key}": value for key, value in result.items()})
    mlflow.log_text(frame.to_csv(index=False), f"predictions/{label}.csv")
    directional = frame.loc[frame.target_return != 0]
    bins = pd.cut(directional.probability_up, np.linspace(0, 1, 11), include_lowest=True)
    reliability = (
        directional.assign(up=(directional.target_return > 0).astype(int))
        .groupby(bins, observed=True)
        .agg(count=("up", "size"), predicted=("probability_up", "mean"), observed=("up", "mean"))
    )
    mlflow.log_text(reliability.to_csv(), f"diagnostics/{label}_calibration.csv")
    return result


def log_model(model: DirectionModel, example: pd.DataFrame, metadata: dict) -> str:
    info = mlflow.sklearn.log_model(
        model,
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        name="model",
        input_example=example,
        signature=infer_signature(example, model.predict(example)),
        metadata=metadata,
        pip_requirements=[
            f"{package}=={version(package)}"
            for package in ("mlflow-skinny", "numpy", "pandas", "scikit-learn", "catboost")
        ],
    )
    return info.model_uri


def run_pair(
    history: pd.DataFrame,
    quote: str,
    protocol: Protocol,
    provenance: dict,
    settings: Settings,
    *,
    promote: bool,
) -> dict:
    frame = training_frame(history)
    development = np.flatnonzero(frame.target_date.dt.date <= protocol.development_end)
    if len(development) < protocol.evaluation_size + protocol.training_size:
        raise ValueError(f"USD/{quote} does not have enough development data")
    cv_indices = development[-protocol.evaluation_size :]
    predictions, scores = {}, {}
    with mlflow.start_run(run_name=f"USD-{quote}", nested=True) as pair_run:
        mlflow.log_params({"pair": f"USD/{quote}", "dataset_sha256": provenance["sha256"]})
        for family in protocol.candidates:
            with mlflow.start_run(run_name=family, nested=True):
                mlflow.log_params(
                    {"family": family, **protocol.model_dump(mode="json", exclude={"candidates"})}
                )
                started = time.perf_counter()
                predicted, windows, model = walk_forward(frame, cv_indices, family, protocol)
                predictions[family] = predicted
                scores[family] = log_predictions(predicted, "cv", protocol)
                mlflow.log_metric("fit_and_evaluate_seconds", time.perf_counter() - started)
                mlflow.log_text(windows.to_csv(index=False), "diagnostics/windows.csv")
                mlflow.log_dict(model.get_params(), "config/model.json")
                log_model(
                    model,
                    frame.iloc[cv_indices[:3]][FEATURES],
                    {
                        "pair": f"USD/{quote}",
                        "feature_set": FEATURE_SET,
                        "dataset_sha256": provenance["sha256"],
                        "stage": "cv_last_window",
                    },
                )
                print(
                    f"USD/{quote} {family}: balanced={scores[family]['balanced_accuracy']:.3f} "
                    f"brier={scores[family]['brier']:.4f}",
                    flush=True,
                )

        def rank(name: str) -> tuple[float, float]:
            return -scores[name]["balanced_accuracy"], scores[name]["brier"]

        baseline = min(BASELINES, key=rank)
        learned = min((name for name in protocol.candidates if name not in BASELINES), key=rank)
        lower, upper = paired_interval(predictions[learned], predictions[baseline], protocol)
        gain = scores[learned]["balanced_accuracy"] - scores[baseline]["balanced_accuracy"]
        validated = (
            gain >= 0.01 and lower > 0 and scores[learned]["brier"] < scores[baseline]["brier"]
        )
        selected = learned if validated else baseline
        summary = {
            "pair": f"USD/{quote}",
            "selected": selected,
            "best_learned": learned,
            "baseline": baseline,
            "validated_signal": validated,
            "balanced_gain": gain,
            "balanced_gain_familywise_95": [lower, upper],
            "cv": scores,
            "selection": "CV only; >=1pp balanced gain, lower CI>0, lower Brier",
        }
        for label, mask in (
            (
                "diagnostic",
                (frame.target_date.dt.date > protocol.development_end)
                & (frame.target_date.dt.date <= protocol.diagnostic_end),
            ),
            ("audit", frame.target_date.dt.date > protocol.diagnostic_end),
        ):
            ids = np.flatnonzero(mask)
            if len(ids):
                predicted, _, _ = walk_forward(frame, ids, selected, protocol)
                summary[label] = log_predictions(predicted, label, protocol)
        with mlflow.start_run(run_name=f"production-{selected}", nested=True):
            production = fit(frame, selected, protocol)
            metadata = {
                "pair": f"USD/{quote}",
                "feature_set": FEATURE_SET,
                "features": FEATURES,
                "target": "next_publication_return_distribution",
                "family": selected,
                "validated_signal": validated,
                "signal_threshold": protocol.signal_threshold,
                "dataset_sha256": provenance["sha256"],
                "evaluation_run_id": pair_run.info.run_id,
                "training_target_end": str(frame.target_date.max().date()),
            }
            mlflow.log_dict(metadata, "provenance.json")
            uri = log_model(production, frame[FEATURES].tail(3), metadata)
            name = f"{settings.direction_model_prefix}-{quote.lower()}-direction"
            registered = mlflow.register_model(uri, name)
            client = MlflowClient()
            client.set_registered_model_alias(name, "candidate", registered.version)
            if promote:
                client.set_registered_model_alias(
                    name, settings.direction_model_alias, registered.version
                )
            summary.update(model_name=name, model_version=str(registered.version))
        mlflow.log_dict(summary, "result.json")
        mlflow.log_text(pd.DataFrame(scores).T.to_csv(), "comparison.csv")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/direction.toml"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    protocol = Protocol.model_validate(tomllib.loads(args.config.read_text()))
    settings = Settings()
    snapshot = args.snapshot or asyncio.run(
        direction_data.collect(settings, Path("data/snapshots/direction"))
    )
    data, manifest = direction_data.load(snapshot)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("fx-predictor-ai-direction")
    with mlflow.start_run(run_name="four-pair-walk-forward") as root:
        mlflow.log_dict(protocol.model_dump(mode="json"), "config/protocol.json")
        mlflow.log_dict(manifest, "data/manifest.json")
        mlflow.log_artifact(str(snapshot), "data")
        for path in [
            *Path(__file__).parent.glob("direction_*.py"),
            args.config,
            Path("uv.lock"),
            Path("pyproject.toml"),
        ]:
            mlflow.log_artifact(str(path), "code" if path.suffix == ".py" else "config")
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
        ).stdout.strip()
        mlflow.log_params(
            {
                "git_revision": revision or "unknown",
                "dataset_sha256": manifest["sha256"],
                "protocol_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            }
        )
        mlflow.set_tag(
            "git_dirty",
            bool(
                subprocess.run(
                    ["git", "status", "--porcelain"], capture_output=True, text=True, check=False
                ).stdout.strip()
            ),
        )
        results = []
        for quote in QUOTES:
            history = data[["date", quote]].dropna().rename(columns={quote: "rate"})
            results.append(
                run_pair(history, quote, protocol, manifest, settings, promote=args.promote)
            )
        report = {
            "run_id": root.info.run_id,
            "snapshot": str(snapshot),
            "protocol": protocol.model_dump(mode="json"),
            "results": results,
        }
        mlflow.log_dict(report, "result.json")
    output = Path("reports/direction") / root.info.run_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({"run_id": root.info.run_id, "report": str(output / "result.json")}), flush=True
    )


if __name__ == "__main__":
    main()
