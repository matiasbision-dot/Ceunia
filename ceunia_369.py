"""Causal, synthetic-data-only CEUNIA 3-6-9 research prototype.

Predictions at index t use data available through t and target the return
from close[t] to close[t+1]. No broker, order routing, or live data is used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

SCALES = (3, 6, 9, 18, 36)
FEATURE_DIM = 9


@dataclass(frozen=True)
class Config:
    learning_rate: float = 0.001
    alpha: float = 2.0
    fee_bps: float = 1.0
    max_position: float = 1.0
    min_coherence: float = 0.6
    session_minutes: int = 390


class FeatureEngine:
    """Build nine deterministic features using only rows up to index t."""

    def __init__(self, config: Config):
        self.config = config

    def compute(self, frame: pd.DataFrame, scale: int, index: int) -> np.ndarray:
        if scale not in SCALES:
            raise ValueError("unsupported_scale")
        if index < scale:
            raise ValueError("insufficient_history")
        if index >= len(frame):
            raise IndexError("index_out_of_range")
        if "close" not in frame or "volume" not in frame:
            raise ValueError("close_and_volume_columns_required")

        window = frame.iloc[: index + 1]
        close = window["close"].astype(float)
        volume = window["volume"].astype(float)
        if not np.isfinite(close.to_numpy()).all() or (close <= 0).any():
            raise ValueError("close_must_be_finite_and_positive")
        if not np.isfinite(volume.to_numpy()).all() or (volume < 0).any():
            raise ValueError("volume_must_be_finite_and_nonnegative")

        returns = np.log(close).diff().dropna()
        if len(returns) < scale:
            raise ValueError("insufficient_return_history")

        ret_1 = float(returns.iloc[-1])
        ret_scale = float(returns.tail(scale).sum())
        vol_scale = float(returns.tail(scale).std(ddof=0))
        volume_scale = float(np.log1p(volume.tail(scale).mean()))

        spread = 0.0
        if "bid" in window.columns and "ask" in window.columns:
            bid = float(window["bid"].iloc[-1])
            ask = float(window["ask"].iloc[-1])
            if not np.isfinite([bid, ask]).all() or bid < 0 or ask < bid:
                raise ValueError("invalid_bid_ask")
            spread = ask - bid

        minute = index % self.config.session_minutes
        phase = 2.0 * np.pi * minute / self.config.session_minutes
        elapsed = minute / self.config.session_minutes
        remaining = 1.0 - elapsed

        features = np.asarray(
            [ret_1, ret_scale, vol_scale, volume_scale, spread,
             np.sin(phase), np.cos(phase), elapsed, remaining],
            dtype=np.float64,
        )
        if features.shape != (FEATURE_DIM,) or not np.isfinite(features).all():
            raise ValueError("invalid_feature_vector")
        return features


class OnlineLinear:
    def __init__(self, dim: int = FEATURE_DIM, learning_rate: float = 0.001):
        if dim <= 0 or learning_rate <= 0:
            raise ValueError("invalid_model_configuration")
        self.weights = np.zeros(dim, dtype=np.float64)
        self.learning_rate = learning_rate

    def _validate(self, features: Iterable[float]) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64).reshape(-1)
        if x.shape != self.weights.shape:
            raise ValueError("feature_dimension_mismatch")
        if not np.isfinite(x).all():
            raise ValueError("features_must_be_finite")
        return x

    def predict(self, features: Iterable[float]) -> float:
        x = self._validate(features)
        return float(x @ self.weights)

    def update(self, features: Iterable[float], target: float) -> None:
        x = self._validate(features)
        if not np.isfinite(target):
            raise ValueError("target_must_be_finite")
        error = self.predict(x) - float(target)
        self.weights -= self.learning_rate * error * x


class ErrorEngine:
    def __init__(self, maxlen: int = 200):
        self.errors = deque(maxlen=maxlen)

    def update(self, actual: float, predicted: float) -> float:
        error = float(actual - predicted)
        self.errors.append(error)
        return error

    def regime_shift(self) -> bool:
        # Require 50 recent observations and at least 50 baseline observations.
        if len(self.errors) < 100:
            return False
        values = np.asarray(self.errors, dtype=np.float64)
        baseline = float(np.std(values[:-50]))
        recent = float(np.std(values[-50:]))
        return recent > 1.5 * max(baseline, 1e-12)


class TradingEngine:
    """Offline sequential simulator; emits signals, never sends orders."""

    def __init__(self, frame: pd.DataFrame, config: Config | None = None):
        if not isinstance(frame, pd.DataFrame) or len(frame) <= max(SCALES) + 1:
            raise ValueError("insufficient_frame")
        self.frame = frame.copy().reset_index(drop=True)
        self.config = config or Config()
        self.features = FeatureEngine(self.config)
        self.models: Dict[int, OnlineLinear] = {
            scale: OnlineLinear(FEATURE_DIM, self.config.learning_rate)
            for scale in SCALES
        }
        self.scores = {scale: 0.0 for scale in SCALES}
        self.errors = ErrorEngine()

    def predict_at(self, index: int) -> Tuple[float, Dict[int, float], float]:
        """Predict the next close-to-close return using information through t."""
        vectors = {
            scale: self.features.compute(self.frame, scale, index)
            for scale in SCALES
        }
        predictions = {
            scale: self.models[scale].predict(vectors[scale])
            for scale in SCALES
        }
        logits = np.asarray(
            [self.config.alpha * self.scores[scale] for scale in SCALES],
            dtype=np.float64,
        )
        logits -= np.max(logits)
        weights = np.exp(np.clip(logits, -60.0, 60.0))
        weights /= weights.sum()
        prediction = float(sum(
            weights[i] * predictions[scale]
            for i, scale in enumerate(SCALES)
        ))
        signs = np.sign(list(predictions.values()))
        coherence = float(abs(np.mean(signs)))
        return prediction, predictions, coherence

    def step(self, index: int) -> dict:
        if index < max(SCALES) or index >= len(self.frame) - 1:
            raise IndexError("step_requires_history_and_next_observation")

        # Prediction is frozen before the next close is read for learning.
        prediction, per_scale, coherence = self.predict_at(index)
        current_close = float(self.frame["close"].iloc[index])
        next_close = float(self.frame["close"].iloc[index + 1])
        if current_close <= 0 or next_close <= 0:
            raise ValueError("close_must_be_positive")
        actual_next_return = float(np.log(next_close / current_close))

        direction = float(np.sign(prediction))
        position = 0.0
        if coherence >= self.config.min_coherence:
            position = float(np.clip(
                prediction, -self.config.max_position, self.config.max_position
            ))

        # Online update occurs only after the next-period outcome is observed.
        for scale in SCALES:
            vector = self.features.compute(self.frame, scale, index)
            self.models[scale].update(vector, actual_next_return)
            error = actual_next_return - per_scale[scale]
            reward = -abs(error) - self.config.fee_bps / 10000.0
            self.scores[scale] = 0.9 * self.scores[scale] + 0.1 * reward

        self.errors.update(actual_next_return, prediction)
        return {
            "index": index,
            "prediction": prediction,
            "actual_next_return": actual_next_return,
            "coherence": coherence,
            "direction": direction,
            "position_signal": position,
        }

    def run(self) -> pd.DataFrame:
        rows = [
            self.step(index)
            for index in range(max(SCALES), len(self.frame) - 1)
        ]
        return pd.DataFrame(rows)


__all__ = ["Config", "ErrorEngine", "FeatureEngine", "FEATURE_DIM",
           "OnlineLinear", "SCALES", "TradingEngine"]
