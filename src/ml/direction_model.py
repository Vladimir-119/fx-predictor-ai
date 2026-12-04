"""Вероятностный прогноз направления и эмпирическое распределение изменения."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.direction_features import FEATURES


class DirectionModel(BaseEstimator):
    """Калибровка на последнем временном блоке, не участвовавшем в fit основной модели.

    Для learned-моделей распределение — смесь эмпирических положительных и отрицательных
    доходностей calibration-блока с предсказанной вероятностью роста. Точечный прогноз —
    медиана этой смеси; интервал — её 10-й и 90-й процентили. Это проверяемое допущение
    о величине движения, а не произвольное преобразование вероятности в цену.
    """

    def __init__(
        self, family: str = "logistic", calibration_size: int = 63, seed: int = 42
    ) -> None:
        self.family = family
        self.calibration_size = calibration_size
        self.seed = seed

    def fit(self, inputs: pd.DataFrame, target: np.ndarray) -> "DirectionModel":
        values = np.asarray(target, dtype=float)
        if len(values) <= self.calibration_size + 100:
            raise ValueError("Not enough observations for chronological calibration")
        self.feature_names_in_ = np.asarray(FEATURES)
        self.n_features_in_ = len(FEATURES)
        self.prior_ = float(((values > 0).sum() + 1) / ((values != 0).sum() + 2))
        recent = values[-self.calibration_size :]
        self.recent_prior_ = float(((recent > 0).sum() + 1) / ((recent != 0).sum() + 2))
        self.up_returns_ = np.sort(recent[recent > 0])
        self.down_returns_ = np.sort(recent[recent < 0])
        if not len(self.up_returns_) or not len(self.down_returns_):
            raise ValueError("Calibration needs both rising and falling observations")
        previous = inputs.return_1.to_numpy() > 0
        self.transition_ = {}
        for state in (False, True):
            selected = values[(previous == state) & (values != 0)]
            self.transition_[state] = float(((selected > 0).sum() + 1) / (len(selected) + 2))
        self.estimator_ = None
        self.calibrator_ = None
        if self.family in {"prior", "recent_prior", "momentum"}:
            return self
        split = len(values) - self.calibration_size
        train_x, calibration_x = inputs.iloc[:split], inputs.iloc[split:]
        train_y, calibration_y = values[:split], values[split:]
        if self.family == "ridge_ar":
            self.estimator_ = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
            self.estimator_.fit(train_x, train_y)
        else:
            if self.family == "logistic":
                self.estimator_ = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.1, max_iter=500)
                )
            elif self.family == "catboost":
                self.estimator_ = CatBoostClassifier(
                    iterations=200,
                    depth=3,
                    learning_rate=0.03,
                    l2_leaf_reg=10,
                    random_seed=self.seed,
                    thread_count=2,
                    verbose=False,
                    allow_writing_files=False,
                )
            else:
                raise ValueError(f"Unknown model family: {self.family}")
            nonzero = train_y != 0
            self.estimator_.fit(train_x.loc[nonzero], (train_y[nonzero] > 0).astype(int))
        scores = self.raw_score(calibration_x)
        nonzero = calibration_y != 0
        if np.std(scores[nonzero]) > 1e-10:
            self.calibrator_ = make_pipeline(
                StandardScaler(), LogisticRegression(C=1.0, max_iter=500)
            )
            self.calibrator_.fit(scores[nonzero, None], (calibration_y[nonzero] > 0).astype(int))
        return self

    def raw_score(self, inputs: pd.DataFrame) -> np.ndarray:
        if self.family == "ridge_ar":
            return self.estimator_.predict(inputs)
        return np.asarray(self.estimator_.predict_proba(inputs))[:, 1]

    def probability(self, inputs: pd.DataFrame) -> np.ndarray:
        if self.family == "prior":
            return np.full(len(inputs), self.prior_)
        if self.family == "momentum":
            return np.array([self.transition_[bool(value > 0)] for value in inputs.return_1])
        if self.family == "recent_prior" or self.calibrator_ is None:
            return np.full(len(inputs), self.recent_prior_)
        return self.calibrator_.predict_proba(self.raw_score(inputs)[:, None])[:, 1]

    def quantile(self, probability: float, level: float) -> float:
        if level <= 1 - probability:
            return float(np.quantile(self.down_returns_, level / (1 - probability)))
        return float(np.quantile(self.up_returns_, (level - (1 - probability)) / probability))

    def predict(self, inputs: pd.DataFrame) -> pd.DataFrame:
        probabilities = np.clip(self.probability(inputs), 1e-6, 1 - 1e-6)
        return pd.DataFrame(
            {
                "probability_up": probabilities,
                "log_return": [self.quantile(p, 0.5) for p in probabilities],
                "lower_return": [self.quantile(p, 0.1) for p in probabilities],
                "upper_return": [self.quantile(p, 0.9) for p in probabilities],
            },
            index=inputs.index,
        )
