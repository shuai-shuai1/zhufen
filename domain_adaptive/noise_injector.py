from __future__ import annotations

import numpy as np
import pandas as pd


class DomainAdaptiveNoise:
    """Inject Gaussian noise to mimic low-SNR validation conditions."""

    def __init__(self, target_snr: float = 5.0, columns: tuple[str, ...] = ("RF", "PW", "PA", "DOA")):
        self.target_snr = float(target_snr)
        self.columns = columns

    def add_noise(self, signal: np.ndarray, snr_db: float | None = None) -> np.ndarray:
        snr = self.target_snr if snr_db is None else float(snr_db)
        signal = signal.astype(np.float32, copy=False)
        signal_power = float(np.var(signal))
        if signal_power <= 1e-12:
            return signal.copy()
        noise_power = signal_power / (10 ** (snr / 10))
        noise = np.random.normal(0.0, np.sqrt(max(noise_power, 1e-12)), size=signal.shape).astype(np.float32)
        return signal + noise

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in self.columns:
            if col in out.columns:
                out[col] = self.add_noise(out[col].to_numpy())
        return out

