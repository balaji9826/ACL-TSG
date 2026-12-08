
"""
Return-based OHLCV preprocessing for ACL-TSG.

Features:
    Open, High, Low, Close -> log returns relative to previous Close
    Volume                  -> log1p(Volume)

The scaler is fitted ONLY on the training partition.
"""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


OHLCV_COLUMNS = ("Open", "High", "Low", "Close", "Volume")

RETURN_COLUMNS = (
    "Open_Return",
    "High_Return",
    "Low_Return",
    "Close_Return",
    "Log_Volume",
)


def ohlcv_to_return_features(data: np.ndarray) -> np.ndarray:
    """Convert an OHLCV array of shape (rows, 5) into return features."""

    data = np.asarray(data, dtype=np.float64)

    if data.ndim != 2 or data.shape[1] != 5:
        raise ValueError("Expected OHLCV data with shape (rows, 5).")

    if len(data) < 2:
        raise ValueError("At least two OHLCV rows are required.")

    if not np.isfinite(data).all():
        raise ValueError("OHLCV data contains NaN or infinite values.")

    prices = data[:, :4]
    volume = data[:, 4]

    if np.any(prices <= 0):
        raise ValueError("OHLC prices must be positive.")

    if np.any(volume < 0):
        raise ValueError("Volume cannot be negative.")

    # Previous closing price is the reference for each row.
    previous_close = np.empty(len(data), dtype=np.float64)
    previous_close[0] = data[0, 3]
    previous_close[1:] = data[:-1, 3]

    price_returns = np.log(prices / previous_close[:, None])
    log_volume = np.log1p(volume)

    return np.column_stack((price_returns, log_volume))


def prepare_return_splits(
    data: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict:
    """
    Transform OHLCV data and create chronological splits.

    The scaler is fitted only on training observations.
    """

    data = np.asarray(data, dtype=np.float64)

    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1.")

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")

    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be below 1.")

    features = ohlcv_to_return_features(data)

    train_end = int(len(features) * train_ratio)
    val_end = int(len(features) * (train_ratio + val_ratio))

    if train_end < 2 or val_end <= train_end or val_end >= len(features):
        raise ValueError("Dataset is too small for the requested splits.")

    train_raw = features[:train_end]
    val_raw = features[train_end:val_end]
    test_raw = features[val_end:]

    scaler = StandardScaler()

    # Fit only on training data.
    train_scaled = scaler.fit_transform(train_raw)
    val_scaled = scaler.transform(val_raw)
    test_scaled = scaler.transform(test_raw)

    return {
        "train": train_scaled.astype(np.float32),
        "validation": val_scaled.astype(np.float32),
        "test": test_scaled.astype(np.float32),
        "scaler": scaler,
        "training_close": data[:train_end, 3].copy(),
        "feature_names": list(RETURN_COLUMNS),
        "train_rows": len(train_raw),
        "validation_rows": len(val_raw),
        "test_rows": len(test_raw),
    }


def inverse_generated_sequences(
    scaled_sequences: np.ndarray,
    scaler: StandardScaler,
    initial_closes: np.ndarray | float,
) -> np.ndarray:
    """
    Convert generated standardized return sequences back to OHLCV.

    Input:
        scaled_sequences: (sequences, time_steps, 5)
        initial_closes: one starting Close price per sequence,
                        or one shared starting price.

    Output:
        (sequences, time_steps, 5) in original OHLCV units.
    """

    generated = np.asarray(scaled_sequences, dtype=np.float64)

    if generated.ndim != 3 or generated.shape[-1] != 5:
        raise ValueError(
            "Expected generated sequences with shape (N, T, 5)."
        )

    if not np.isfinite(generated).all():
        raise ValueError("Generated sequences contain non-finite values.")

    n_sequences, time_steps, _ = generated.shape

    # Undo standardization.
    flat = generated.reshape(-1, 5)
    features = scaler.inverse_transform(flat)
    features = features.reshape(n_sequences, time_steps, 5)

    anchors = np.asarray(initial_closes, dtype=np.float64)

    if anchors.ndim == 0:
        anchors = np.full(n_sequences, float(anchors))

    if anchors.shape != (n_sequences,):
        raise ValueError(
            "initial_closes must be a scalar or one value per sequence."
        )

    if not np.isfinite(anchors).all() or np.any(anchors <= 0):
        raise ValueError("Initial closing prices must be finite and positive.")

    result = np.empty_like(features)

    for sequence_index in range(n_sequences):
        previous_close = anchors[sequence_index]

        for time_index in range(time_steps):
            row = features[sequence_index, time_index]

            # Reconstruct prices from log returns.
            with np.errstate(over="raise", invalid="raise"):
                try:
                    prices = previous_close * np.exp(row[:4])
                    volume = np.expm1(row[4])
                except FloatingPointError as exc:
                    raise ValueError(
                        "Generated return is too large to reconstruct safely."
                    ) from exc

            if not np.isfinite(prices).all() or not np.isfinite(volume):
                raise ValueError("Inverse transformation produced invalid values.")

            result[sequence_index, time_index, :4] = prices
            result[sequence_index, time_index, 4] = max(0.0, volume)

            previous_close = prices[3]

    return result.astype(np.float64)


def sample_initial_closes(
    training_close: np.ndarray,
    n_sequences: int,
    seed: int = 42,
) -> np.ndarray:
    """Sample starting Close prices from the training partition."""

    training_close = np.asarray(training_close, dtype=np.float64)

    if training_close.ndim != 1 or len(training_close) == 0:
        raise ValueError("training_close must be a non-empty 1D array.")

    if not np.isfinite(training_close).all() or np.any(training_close <= 0):
        raise ValueError("Training Close values must be positive and finite.")

    if n_sequences < 1:
        raise ValueError("n_sequences must be positive.")

    rng = np.random.default_rng(seed)

    return rng.choice(training_close, size=n_sequences, replace=True)
