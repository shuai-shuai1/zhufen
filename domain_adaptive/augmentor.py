from __future__ import annotations

import random
import numpy as np
import pandas as pd

from .noise_injector import DomainAdaptiveNoise
from .measurement_error import MeasurementError
from .signal_loss import SignalLoss
from .signal_interleaving import SignalInterleaving


class DomainAdaptiveAugmentor:
    """Combined augmentor for domain shift mitigation."""

    def __init__(
        self,
        target_snr: float = 5.0,
        error_ratio: float = 0.05,
        loss_rate_range: tuple[float, float] = (0.05, 0.15),
        n_signals_range: tuple[int, int] = (4, 12),
    ):
        self.noise_injector = DomainAdaptiveNoise(target_snr=target_snr)
        self.error_simulator = MeasurementError(error_ratio=error_ratio)
        self.loss_simulator = SignalLoss()
        self.interleaver = SignalInterleaving(n_signals_range=n_signals_range)
        self.loss_rate_range = loss_rate_range

    def _difficulty_params(self, difficulty: str) -> tuple[int, float, float]:
        if difficulty == "easy":
            return np.random.randint(4, 6), 0.10, 0.05
        if difficulty == "medium":
            return np.random.randint(6, 10), 0.20, 0.10
        if difficulty == "hard":
            return np.random.randint(10, 13), 0.30, 0.15
        return np.random.randint(4, 13), 0.20, np.random.uniform(*self.loss_rate_range)

    def augment_training_data(self, df_list: list[pd.DataFrame], difficulty: str = "medium") -> pd.DataFrame:
        n_signals, noise_level, loss_rate = self._difficulty_params(difficulty)
        mixed_df = self.interleaver.interleave(df_list, noise_level=noise_level, n_signals=n_signals)
        mixed_df = self.noise_injector.transform(mixed_df)
        mixed_df = self.error_simulator.transform(mixed_df)
        mixed_df = self.loss_simulator.transform(mixed_df, loss_rate=loss_rate)
        return mixed_df

    def generate_training_batch(
        self,
        df_list: list[pd.DataFrame],
        batch_size: int = 100,
        window_size: int = 1024,
        difficulty: str = "mixed",
    ) -> list[pd.DataFrame]:
        windows: list[pd.DataFrame] = []
        for _ in range(batch_size):
            cur_diff = random.choice(["easy", "medium", "hard"]) if difficulty == "mixed" else difficulty
            mixed_df = self.augment_training_data(df_list, cur_diff)
            if len(mixed_df) < window_size:
                continue
            start = random.randint(0, len(mixed_df) - window_size)
            window = mixed_df.iloc[start : start + window_size].copy()
            windows.append(window)
        return windows

