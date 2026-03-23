from __future__ import annotations

import random
import numpy as np
import pandas as pd


class SignalInterleaving:
    """Mix multiple single-class signals into an interleaved pulse stream."""

    def __init__(self, n_signals_range: tuple[int, int] = (4, 12)):
        self.n_signals_range = n_signals_range

    def _perturb_signal(self, df: pd.DataFrame, noise_level: float) -> pd.DataFrame:
        out = df.copy()
        if "RF" in out.columns:
            out["RF"] = out["RF"] * np.random.uniform(0.8, 1.2) + np.random.uniform(-100, 100) * noise_level
        if "PW" in out.columns:
            out["PW"] = out["PW"] * np.random.uniform(0.5, 2.0) + np.random.uniform(-5, 5) * noise_level
        if "DOA" in out.columns:
            out["DOA"] = out["DOA"] + np.random.uniform(-30, 30) * noise_level
        if "TOA" in out.columns:
            out["TOA"] = out["TOA"] * np.clip(np.random.normal(1.0, 0.08), 0.7, 1.4)
            out["TOA"] = out["TOA"] + np.random.uniform(0, 5)
        return out

    def interleave(self, df_list: list[pd.DataFrame], noise_level: float = 0.2, n_signals: int | None = None) -> pd.DataFrame:
        if len(df_list) == 0:
            raise ValueError("df_list is empty")
        if n_signals is None:
            low, high = self.n_signals_range
            n_signals = np.random.randint(low, high + 1)
        n_signals = max(1, min(int(n_signals), len(df_list)))
        selected = random.sample(df_list, n_signals)

        perturbed = [self._perturb_signal(df, noise_level) for df in selected]
        mixed_df = pd.concat(perturbed, ignore_index=True)
        mixed_df = mixed_df.sort_values("TOA").reset_index(drop=True)
        return mixed_df

