"""Dataset loaders for numeric time-series CSV files."""

from pathlib import Path

import numpy as np
import pandas as pd


def _resolve_csv_path(file_path: str | Path) -> Path:
    path = Path(file_path)
    if path.suffix.lower() != ".csv":
        path = path.with_name(path.name + ".csv")
    if not path.exists():
        raise FileNotFoundError(f"CSV dataset not found: {path}")
    if not path.is_file():
        raise ValueError(f"CSV dataset path is not a file: {path}")
    return path


def load_dataset(file_path: str | Path) -> np.ndarray:
    """Load a numeric time series from the requested CSV path.

    CSV row order is preserved. The duplicate ``Adj_Close`` feature is
    removed for the project's stock benchmark, matching its previous behavior.
    Other CSV paths are read directly; missing files never fall back to
    generated sine data.
    """

    path = _resolve_csv_path(file_path)
    frame = pd.read_csv(path)
    if frame.empty or len(frame.columns) == 0:
        raise ValueError(f"CSV dataset contains no observations or columns: {path}")

    # Preserve the original stock benchmark's duplicate-feature handling and
    # feature order, including UUID-prefixed copies uploaded by the API.
    if path.name.lower().endswith("stock_data.csv") and "Adj_Close" in frame.columns:
        frame = frame.drop(columns=["Adj_Close"])

    try:
        numeric_frame = frame.apply(pd.to_numeric, errors="raise")
        data = numeric_frame.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"CSV dataset must contain numeric feature columns: {path}"
        ) from exc

    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"CSV dataset must contain a non-empty numeric table: {path}")
    return data


def load_from_csv(file_path: str | Path) -> pd.DataFrame:
    """Load the full CSV as a DataFrame without benchmark-specific columns removed."""

    return pd.read_csv(_resolve_csv_path(file_path))
