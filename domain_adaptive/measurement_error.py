from __future__ import annotations

import numpy as np
import pandas as pd


class MeasurementError:
    """Simulate systematic + random measurement errors."""

    def __init__(self, error_ratio: float = 0.05, columns: tuple[str, ...] = ("RF", "PW", "PA", "DOA")):
        self.error_ratio = float(error_ratio)
        self.columns = columns

    def add_systematic_error(self, signal: np.ndarray) -> np.ndarray:
        mean = float(np.mean(signal))
        offset = np.random.uniform(-0.1, 0.1) * mean
        return signal + offset

    def add_random_error(self, signal: np.ndarray) -> np.ndarray:
        std = float(np.std(signal))
        if std <= 1e-12:
            return signal.copy()
        error = np.random.normal(0.0, self.error_ratio * std, size=signal.shape).astype(np.float32)
        return signal + error

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            if col in out.columns:
                arr = out[col].to_numpy().astype(np.float32, copy=False)
                arr = self.add_systematic_error(arr)
                arr = self.add_random_error(arr)
                out[col] = arr
        return out

